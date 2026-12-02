"""Structural retrieval leakage controls, the evidence flag, literature provenance."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from molgate.features.fingerprints import spec_from_name
from molgate.retrieval.evidence_flag import (
    CONFLICTS,
    INSUFFICIENT,
    MIXED,
    SUPPORTS,
    compute_flag,
)
from molgate.retrieval.literature import (
    NO_SOURCE,
    LiteratureRetriever,
    build_query,
    load_corpus,
    load_synonyms,
    retrieve_literature,
)
from molgate.retrieval.structural import (
    StructuralIndex,
    neighbor_label_score,
    select_fingerprint,
)


@pytest.fixture
def index_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "inchikey": [f"K{i:02d}-FIXTURE-N" for i in range(6)],
            "smiles": [
                "c1ccccc1",
                "Cc1ccccc1",
                "Oc1ccccc1",
                "Clc1ccccc1",
                "CCO",
                "CCCCCCCCO",
            ],
            "mol_ids": [f"FIX{i:04d}" for i in range(6)],
            "NR-AhR": [1.0, 1.0, 0.0, 1.0, 0.0, float("nan")],
            "split": ["train"] * 6,
        }
    )


# --- leakage controls -----------------------------------------------------

def test_index_refuses_non_training_molecules(index_frame):
    leaky = index_frame.copy()
    leaky.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="hard rule 2"):
        StructuralIndex.build(leaky, "NR-AhR", spec_from_name("ecfp4"))


def test_index_accepts_a_pure_training_frame(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    assert len(index) == 6


def test_query_excludes_its_own_inchikey(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    # Query with benzene, which IS in the index.
    result = index.query("c1ccccc1", query_inchikey="K00-FIXTURE-N", top_k=5)
    assert result.n_excluded_same_inchikey == 1
    returned = {n.inchikey for n in result.neighbors}
    assert "K00-FIXTURE-N" not in returned
    # A self-match would have had similarity 1.0.
    assert all(n.similarity < 1.0 for n in result.neighbors)


def test_query_without_an_inchikey_excludes_nothing(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    result = index.query("c1ccccc1", top_k=5)
    assert result.n_excluded_same_inchikey == 0
    assert result.neighbors[0].similarity == pytest.approx(1.0)


def test_excluding_everything_returns_no_suitable_source(index_frame):
    single = index_frame.iloc[:1]
    index = StructuralIndex.build(single, "NR-AhR", spec_from_name("ecfp4"))
    result = index.query("c1ccccc1", query_inchikey="K00-FIXTURE-N", top_k=3)
    assert result.neighbors == []
    assert result.as_dict()["message"] == NO_SOURCE


# --- neighbor payload -----------------------------------------------------

def test_neighbors_carry_identifier_similarity_label_and_scaffold_flag(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    result = index.query("Cc1ccccc1", query_inchikey="UNSEEN-FIXTURE-N", top_k=4)
    assert result.neighbors
    for n in result.neighbors:
        d = n.as_dict()
        assert d["inchikey"]
        assert d["mol_ids"]
        assert 0.0 <= d["tanimoto_similarity"] <= 1.0
        assert "endpoint_label" in d
        assert isinstance(d["scaffold_match"], bool)


def test_unmeasured_neighbor_label_is_reported_as_not_measured(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    result = index.query("CCCCCCCCO", query_inchikey="UNSEEN-FIXTURE-N", top_k=6)
    unlabelled = [n for n in result.neighbors if not n.label_observed]
    assert unlabelled, "the fixture index has one molecule with a missing label"
    assert unlabelled[0].as_dict()["endpoint_label"] == "not measured"
    assert unlabelled[0].label is None


def test_neighbors_are_ordered_by_descending_similarity(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    result = index.query("Oc1ccccc1", query_inchikey="UNSEEN-FIXTURE-N", top_k=6)
    sims = [n.similarity for n in result.neighbors]
    assert sims == sorted(sims, reverse=True)


def test_query_validates_top_k(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    with pytest.raises(ValueError, match="top_k must be >= 1"):
        index.query("CCO", top_k=0)


def test_retrieval_is_deterministic(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    a = index.query("Cc1ccccc1", query_inchikey="X", top_k=3).as_dict()
    b = index.query("Cc1ccccc1", query_inchikey="X", top_k=3).as_dict()
    assert a == b


# --- fingerprint selection uses validation only --------------------------

def test_fingerprint_selection_reports_every_candidate(fixture_config, index_frame):
    val = pd.DataFrame(
        {
            "inchikey": ["V1-FIXTURE-N", "V2-FIXTURE-N", "V3-FIXTURE-N"],
            "smiles": ["Brc1ccccc1", "CCCO", "Nc1ccccc1"],
            "mol_ids": ["FIXV1", "FIXV2", "FIXV3"],
            "NR-AhR": [1.0, 0.0, 1.0],
        }
    )
    selection = select_fingerprint(index_frame, val, "NR-AhR", fixture_config)
    payload = selection.as_dict()
    assert payload["selected_on"] == "validation"
    assert set(payload["auroc_by_candidate"]) == {"ecfp4", "fcfp4", "atompair", "maccs"}
    assert payload["selection_criterion"] == "highest neighbor-label AUROC"
    assert selection.selected in payload["auroc_by_candidate"]


def test_neighbor_label_score_flags_molecules_with_no_usable_neighbors(index_frame):
    index = StructuralIndex.build(index_frame, "NR-AhR", spec_from_name("ecfp4"))
    val = pd.DataFrame(
        {
            "inchikey": ["V1-FIXTURE-N"],
            "smiles": ["Cc1ccccc1"],
            "NR-AhR": [float("nan")],
        }
    )
    scores, labels, mask = neighbor_label_score(index, val, top_k=3)
    # The label is missing, so the molecule cannot be scored.
    assert mask.sum() == 0
    assert scores.shape == (1,)


# --- the evidence flag ---------------------------------------------------

class _N:
    """Minimal neighbor stand-in for flag tests."""

    def __init__(self, similarity: float, label: float | None):
        self.similarity = similarity
        self.label = label
        self.label_observed = label is not None


def test_flag_insufficient_when_too_few_qualifying_neighbors():
    neighbors = [_N(0.9, 1.0), _N(0.1, 1.0), _N(0.05, 0.0)]
    out = compute_flag(neighbors, 1, s_min=0.5, m=3, q_hi=0.75, q_lo=0.25)
    assert out.flag == INSUFFICIENT
    assert out.n_qualifying == 1
    assert out.agreeing_fraction is None


def test_flag_supports_when_neighbors_agree():
    neighbors = [_N(0.9, 1.0), _N(0.8, 1.0), _N(0.7, 1.0), _N(0.6, 0.0)]
    out = compute_flag(neighbors, 1, s_min=0.5, m=3, q_hi=0.75, q_lo=0.25)
    assert out.flag == SUPPORTS
    assert out.agreeing_fraction == pytest.approx(0.75)
    assert out.n_agreeing == 3


def test_flag_conflicts_when_neighbors_disagree():
    neighbors = [_N(0.9, 0.0), _N(0.8, 0.0), _N(0.7, 0.0), _N(0.6, 1.0)]
    out = compute_flag(neighbors, 1, s_min=0.5, m=3, q_hi=0.75, q_lo=0.25)
    assert out.flag == CONFLICTS
    assert out.agreeing_fraction == pytest.approx(0.25)


def test_flag_mixed_between_the_thresholds():
    neighbors = [_N(0.9, 1.0), _N(0.8, 1.0), _N(0.7, 0.0), _N(0.6, 0.0)]
    out = compute_flag(neighbors, 1, s_min=0.5, m=3, q_hi=0.75, q_lo=0.25)
    assert out.flag == MIXED
    assert out.agreeing_fraction == pytest.approx(0.5)


def test_unlabelled_neighbors_are_excluded_from_m_and_q_but_reported():
    # Three similar neighbors, but two have no measured label.
    neighbors = [_N(0.9, 1.0), _N(0.9, None), _N(0.9, None)]
    out = compute_flag(neighbors, 1, s_min=0.5, m=3, q_hi=0.75, q_lo=0.25)
    assert out.flag == INSUFFICIENT
    assert out.n_qualifying == 1
    assert out.n_similar_unlabelled == 2
    assert "no label" in out.explanation


def test_flag_never_reports_the_prediction_as_an_output():
    neighbors = [_N(0.9, 0.0), _N(0.9, 0.0), _N(0.9, 0.0)]
    out = compute_flag(neighbors, 1, s_min=0.5, m=3, q_hi=0.75, q_lo=0.25)
    payload = out.as_dict()
    assert payload["advisory_only"] is True
    assert "prediction" not in payload


def test_flag_validates_its_parameters():
    neighbors = [_N(0.9, 1.0)]
    with pytest.raises(ValueError, match="s_min must be in"):
        compute_flag(neighbors, 1, s_min=1.5, m=1, q_hi=0.75, q_lo=0.25)
    with pytest.raises(ValueError, match="m must be >= 1"):
        compute_flag(neighbors, 1, s_min=0.5, m=0, q_hi=0.75, q_lo=0.25)
    with pytest.raises(ValueError, match="q_lo <= q_hi"):
        compute_flag(neighbors, 1, s_min=0.5, m=1, q_hi=0.2, q_lo=0.8)
    with pytest.raises(ValueError, match="predicted_class must be"):
        compute_flag(neighbors, 2, s_min=0.5, m=1, q_hi=0.75, q_lo=0.25)


# --- literature ----------------------------------------------------------

def test_corpus_loads_with_full_provenance(fixture_dir):
    passages, report = load_corpus(fixture_dir / "literature_fixture.jsonl")
    assert report["exists"] is True
    assert report["n_records"] == 6
    for p in passages:
        assert p.passage_id
        assert p.text
    # The passage with an empty identifier is reported, not hidden.
    assert report["passages_without_identifier"] == ["FIXP0006"]


def test_missing_corpus_is_reported_and_returns_no_source(tmp_path):
    passages, report = load_corpus(tmp_path / "nope.jsonl")
    assert passages == []
    assert report["exists"] is False
    assert any("not found" in e for e in report["errors"])

    retriever = LiteratureRetriever(passages)
    out = retriever.search(["ahr", "assay"], top_k=3, min_score=0.0)
    assert out.passages == []
    assert out.as_dict()["message"] == NO_SOURCE


def test_empty_corpus_returns_no_source():
    retriever = LiteratureRetriever([])
    out = retriever.search(["anything"], top_k=3, min_score=0.0)
    assert out.as_dict()["n_passages"] == 0
    assert out.as_dict()["message"] == NO_SOURCE


def test_low_score_is_rejected_by_the_cutoff(fixture_dir):
    passages, _ = load_corpus(fixture_dir / "literature_fixture.jsonl")
    retriever = LiteratureRetriever(passages)
    out = retriever.search(["aryl", "hydrocarbon", "receptor"], top_k=3, min_score=10_000.0)
    assert out.passages == []
    assert NO_SOURCE in out.as_dict()["message"]
    assert "below the cutoff" in out.as_dict()["message"]


def test_retrieved_passages_keep_every_provenance_field(fixture_dir):
    passages, _ = load_corpus(fixture_dir / "literature_fixture.jsonl")
    retriever = LiteratureRetriever(passages)
    out = retriever.search(
        ["aryl", "hydrocarbon", "receptor", "ahr", "activation"], top_k=2, min_score=0.0
    )
    assert out.passages
    for hit in out.as_dict()["passages"]:
        assert hit["passage_id"]
        assert "title" in hit
        assert "doi_or_url" in hit
        assert "year" in hit
        assert "score" in hit
        assert "min_score_cutoff" in hit


def test_a_passage_without_an_identifier_says_so(fixture_dir):
    passages, _ = load_corpus(fixture_dir / "literature_fixture.jsonl")
    no_id = [p for p in passages if p.passage_id == "FIXP0006"][0]
    assert no_id.as_dict()["doi_or_url"] == "no identifier in corpus"


def test_query_never_consists_of_smiles_alone():
    terms = build_query(
        assay_description="aryl hydrocarbon receptor activation assay",
        task_keywords=["in vitro"],
        synonyms=["benzene"],
    )
    assert "aryl" in terms
    assert "benzene" in terms
    # The function has no SMILES parameter at all.
    import inspect

    assert "smiles" not in inspect.signature(build_query).parameters


def test_empty_query_is_an_error():
    with pytest.raises(ValueError, match="query is empty"):
        build_query(assay_description="", task_keywords=[], synonyms=[])


def test_missing_assay_description_returns_no_source(fixture_config, fixture_dir):
    fixture_config.set("retrieval.literature.assay_descriptions", {})
    out = retrieve_literature(fixture_config, "NR-AhR")
    assert out.passages == []
    assert "no assay description configured" in out.as_dict()["message"]


def test_disabled_literature_channel_returns_no_passages(fixture_config):
    fixture_config.set("retrieval.literature.enabled", False)
    out = retrieve_literature(fixture_config, "NR-AhR")
    assert out.as_dict()["retriever"] == "disabled"
    assert out.passages == []


def test_tfidf_fallback_works(fixture_dir):
    passages, _ = load_corpus(fixture_dir / "literature_fixture.jsonl")
    retriever = LiteratureRetriever(passages, retriever="tfidf")
    assert retriever.backend == "tfidf"
    out = retriever.search(["aryl", "hydrocarbon", "receptor"], top_k=2, min_score=0.0)
    assert out.passages


def test_unknown_retriever_is_rejected(fixture_dir):
    passages, _ = load_corpus(fixture_dir / "literature_fixture.jsonl")
    with pytest.raises(ValueError, match="must be 'bm25' or 'tfidf'"):
        LiteratureRetriever(passages, retriever="dense")


def test_corpus_schema_violations_are_reported(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"passage_id": "A", "title": "t", "text": "x"}) + "\n"
        + json.dumps(
            {"passage_id": "", "title": "t", "doi_or_url": "", "year": 1, "text": "x"}
        )
        + "\n"
        + json.dumps(
            {"passage_id": "B", "title": "t", "doi_or_url": "", "year": 1, "text": ""}
        )
        + "\n",
        encoding="utf-8",
    )
    passages, report = load_corpus(bad)
    assert passages == []
    assert len(report["errors"]) == 3
    assert any("missing field" in e for e in report["errors"])
    assert any("empty passage_id" in e for e in report["errors"])
    assert any("empty text" in e for e in report["errors"])


def test_duplicate_passage_ids_are_skipped_and_counted(tmp_path):
    path = tmp_path / "dupes.jsonl"
    record = {"passage_id": "A", "title": "t", "doi_or_url": "u", "year": 2000, "text": "x y"}
    path.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    passages, report = load_corpus(path)
    assert len(passages) == 1
    assert report["n_duplicate_ids_skipped"] == 1


def test_synonyms_file_is_optional(tmp_path, fixture_dir):
    assert load_synonyms(None) == {}
    assert load_synonyms(tmp_path / "missing.json") == {}
    loaded = load_synonyms(fixture_dir / "synonyms_fixture.json")
    assert "LFQSCWFLJHTTHZ-UHFFFAOYSA-N" in loaded


def test_structural_and_literature_stay_separate_channels(fixture_config, index_frame, fixture_dir):
    from molgate.retrieval.structural import build_index_from_config

    index = build_index_from_config(index_frame, "NR-AhR", "ecfp4", fixture_config)
    structural = index.query("Cc1ccccc1", query_inchikey="X", top_k=3).as_dict()
    literature = retrieve_literature(fixture_config, "NR-AhR").as_dict()

    assert structural["channel"] == "structural"
    assert literature["channel"] == "literature"
    # Neither payload contains the other's records.
    assert "passages" not in structural
    assert "neighbors" not in literature
