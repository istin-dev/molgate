"""Audit export and scoring, plus the paper-table script's fixture refusal."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from molgate.eval.audit import (
    SCORE_COLUMNS,
    cohens_kappa,
    export_audit_sheet,
    score_audit,
    stratified_sample,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from make_paper_tables import (  # noqa: E402
    FixtureRunRefused,
    assert_real_run,
    build_tables,
)
from make_paper_tables import main as tables_main  # noqa: E402


def _cases(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "inchikey": [f"K{i:03d}-FIXTURE-N" for i in range(n)],
            "smiles": ["c1ccccc1"] * n,
            "prediction": [i % 2 for i in range(n)],
            "calibrated_probability": [0.5 + 0.02 * i for i in range(n)],
            "reliability": [0.5 + 0.02 * i for i in range(n)],
            "route": ["FAST" if i % 2 else "EVIDENCE" for i in range(n)],
            "evidence_flag": [
                ["SUPPORTS", "CONFLICTS", "MIXED", "INSUFFICIENT"][i % 4]
                for i in range(n)
            ],
            "n_structural_neighbors": [3] * n,
            "n_literature_passages": [1] * n,
            "summary_provider": ["template"] * n,
        }
    )


# --- stratified sampling -------------------------------------------------

def test_stratified_sample_is_seeded_and_sized():
    cases = _cases(20)
    a = stratified_sample(cases, sample_size=8, stratify_by=["route"], seed=1)
    b = stratified_sample(cases, sample_size=8, stratify_by=["route"], seed=1)
    c = stratified_sample(cases, sample_size=8, stratify_by=["route"], seed=2)
    assert len(a) == 8
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_stratified_sample_covers_every_stratum():
    cases = _cases(20)
    sample = stratified_sample(cases, sample_size=8, stratify_by=["route"], seed=0)
    assert set(sample["route"]) == {"FAST", "EVIDENCE"}


def test_sample_size_larger_than_the_pool_returns_everything():
    cases = _cases(6)
    sample = stratified_sample(cases, sample_size=50, stratify_by=["route"], seed=0)
    assert len(sample) == 6


def test_stratify_by_a_missing_column_is_an_error():
    with pytest.raises(ValueError, match="Cannot stratify by"):
        stratified_sample(_cases(4), sample_size=2, stratify_by=["nope"], seed=0)


def test_sample_size_is_validated():
    with pytest.raises(ValueError, match="sample_size must be >= 1"):
        stratified_sample(_cases(4), sample_size=0, stratify_by=["route"], seed=0)


# --- audit export --------------------------------------------------------

def test_export_leaves_score_columns_empty(tmp_path):
    path, report = export_audit_sheet(
        _cases(12),
        tmp_path / "sheet.csv",
        sample_size=6,
        stratify_by=["route"],
        seed=0,
        data_source="fixture",
    )
    sheet = pd.read_csv(path, keep_default_na=False)
    assert len(sheet) == 6
    assert "case_id" in sheet.columns
    for column in SCORE_COLUMNS:
        assert column in sheet.columns
        assert (sheet[column] == "").all(), (
            f"{column} must be exported empty; the system never fills the rubric"
        )
    assert report["fixture_warning"] == "FIXTURE, not Tox21 results"
    assert report["n_exported"] == 6


def test_export_carries_data_source(tmp_path):
    path, report = export_audit_sheet(
        _cases(8),
        tmp_path / "sheet.csv",
        sample_size=4,
        stratify_by=["route"],
        seed=0,
        data_source="tox21",
    )
    sheet = pd.read_csv(path)
    assert (sheet["data_source"] == "tox21").all()
    assert "fixture_warning" not in report


# --- Cohen's kappa -------------------------------------------------------

def test_kappa_is_one_for_perfect_agreement():
    out = cohens_kappa(["0", "1", "2", "1"], ["0", "1", "2", "1"])
    assert out["value"] == pytest.approx(1.0)
    assert out["n_pairs"] == 4


def test_kappa_is_near_zero_for_chance_agreement():
    a = ["0", "1"] * 25
    b = ["0", "1", "1", "0"] * 12 + ["0", "1"]
    out = cohens_kappa(a, b)
    assert abs(out["value"]) < 0.3


def test_kappa_excludes_blank_and_na_pairs_and_counts_them():
    out = cohens_kappa(["1", "", "2", "NA"], ["1", "2", "2", "1"])
    assert out["n_pairs"] == 2
    assert out["n_excluded"] == 2


def test_kappa_unavailable_with_no_usable_pairs():
    out = cohens_kappa(["", "NA"], ["", ""])
    assert out["value"] == "unavailable"
    assert out["n_pairs"] == 0


def test_kappa_unavailable_when_one_category_is_used_throughout():
    out = cohens_kappa(["1"] * 5, ["1"] * 5)
    assert out["value"] == "unavailable"
    assert "single category" in out["reason"]
    assert out["observed_agreement"] == pytest.approx(1.0)


# --- audit scoring -------------------------------------------------------

def _filled_sheet(path: Path, traceability: list[int], claims: list[int]) -> None:
    n = len(traceability)
    pd.DataFrame(
        {
            "case_id": [f"case{i:04d}" for i in range(n)],
            "assay_match": [2, 1, 2, 0][:n],
            "chemical_relevance": [2, 2, 1, 1][:n],
            "source_quality": [2, 1, 1, 0][:n],
            "traceability": traceability,
            "unsupported_claims": claims,
            "flag_agreement": ["agree", "agree", "disagree", "agree"][:n],
            "summary_provider": ["template"] * n,
            "data_source": ["fixture"] * n,
        }
    ).to_csv(path, index=False)


def test_score_audit_computes_kappa_and_rates(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    _filled_sheet(a, [2, 2, 1, 0], [0, 0, 1, 2])
    _filled_sheet(b, [2, 1, 1, 0], [0, 1, 1, 2])

    out = score_audit(a, b)
    assert out["n_paired_cases"] == 4
    assert "traceability" in out["kappa"]
    assert out["citation_support_rate"]["reviewer_a"]["value"] == pytest.approx(0.5)
    assert out["citation_support_rate"]["reviewer_b"]["value"] == pytest.approx(0.25)
    assert out["unsupported_claim_rate"]["reviewer_a"]["value"] == pytest.approx(0.75)
    assert out["fixture_warning"] == "FIXTURE, not Tox21 results"


def test_score_audit_requires_case_ids(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    pd.DataFrame({"traceability": [2]}).to_csv(a, index=False)
    pd.DataFrame({"traceability": [2]}).to_csv(b, index=False)
    with pytest.raises(ValueError, match="case_id"):
        score_audit(a, b)


def test_score_audit_rejects_unrelated_sheets(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    pd.DataFrame({"case_id": ["case0000"], "traceability": [2]}).to_csv(a, index=False)
    pd.DataFrame({"case_id": ["other999"], "traceability": [2]}).to_csv(b, index=False)
    with pytest.raises(ValueError, match="share no case_id"):
        score_audit(a, b)


# --- the table script refuses fixture runs ------------------------------

def test_assert_real_run_refuses_fixture():
    with pytest.raises(FixtureRunRefused, match="FIXTURE run"):
        assert_real_run({"data_source": "fixture"})


def test_assert_real_run_refuses_a_missing_data_source():
    with pytest.raises(FixtureRunRefused, match="no `data_source`"):
        assert_real_run({})


def test_assert_real_run_refuses_an_unknown_data_source():
    with pytest.raises(FixtureRunRefused, match="Unexpected data_source"):
        assert_real_run({"data_source": "synthetic"})


def test_assert_real_run_accepts_tox21():
    assert_real_run({"data_source": "tox21"})  # must not raise


def test_build_tables_refuses_a_fixture_metrics_file():
    with pytest.raises(FixtureRunRefused):
        build_tables({"data_source": "fixture", "endpoint": "NR-AhR"})


def test_table_script_exits_with_a_refusal_code(tmp_path, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text(
        json.dumps({"data_source": "fixture", "endpoint": "NR-AhR"}), encoding="utf-8"
    )
    code = tables_main([str(run_dir)])
    assert code == 3
    captured = capsys.readouterr()
    assert "REFUSED" in captured.err
    assert "fixture" in captured.err


def test_table_script_renders_a_real_run(tmp_path):
    metrics = {
        "data_source": "tox21",
        "run_id": "evaluate-test",
        "endpoint": "NR-AhR",
        "dataset_version": "tox21-moleculenet-2017",
        "split_method": "scaffold",
        "split_seed": 20240101,
        "calibration_method": "temperature",
        "calibration_temperature": 1.234,
        "reliability_score": "r3",
        "gate_threshold": 0.712,
        "gate_threshold_mode": "budget",
        "retrieval_fingerprint": "ecfp4",
        "eval_seeds": [1, 2, 3],
        "test_metrics": {
            "n_scored": 600,
            "n_excluded_missing": 120,
            "roc_auc": 0.81,
            "pr_auc": 0.44,
            "brier": 0.09,
            "ece": {"value": 0.05, "n_bins": 15},
        },
        "bootstrap": {
            "roc_auc": {"point_estimate": 0.81, "ci": {"lower": 0.76, "upper": 0.86}},
            "pr_auc": {"point_estimate": 0.44, "ci": {"lower": 0.33, "upper": 0.55}},
        },
        "seed_aggregates": {
            "roc_auc": {"mean": 0.81, "sd": 0.01, "n_seeds": 3},
        },
        "routing_policies": {
            "gate": {
                "retrieval_rate": 0.3,
                "fast_path_selective_risk": 0.1,
                "error_capture": 0.55,
                "error_enrichment": 1.8,
            },
            "oracle": {
                "retrieval_rate": 0.2,
                "fast_path_selective_risk": 0.0,
                "error_capture": 1.0,
                "error_enrichment": 5.0,
            },
            "random": {
                "retrieval_rate": {"mean": 0.3, "sd": 0.0},
                "fast_path_selective_risk": {"mean": 0.2, "sd": 0.02},
                "error_capture": {"mean": 0.3, "sd": 0.04},
                "error_enrichment": {"mean": 1.0, "sd": 0.1},
            },
        },
    }
    out = build_tables(metrics)
    assert r"\begin{table}" in out
    assert "0.810" in out
    assert "[0.760, 0.860]" in out
    assert "Gate (ours)" in out
    assert "Oracle" in out
    # The random policy's spread is rendered as mean +/- sd.
    assert r"$\pm$" in out
    # Provenance is carried into the paper.
    assert "tox21-moleculenet-2017" in out
    assert "ecfp4" in out


def test_tables_print_unavailable_rather_than_a_number():
    metrics = {
        "data_source": "tox21",
        "endpoint": "NR-AhR",
        "test_metrics": {
            "roc_auc": {"value": "unavailable", "reason": "one-class split"},
            "pr_auc": {"value": "unavailable", "reason": "one-class split"},
        },
    }
    out = build_tables(metrics)
    assert "unavailable" in out
    assert "0.000" not in out
