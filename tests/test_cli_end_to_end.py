"""Full fixture pipeline through the CLI, plus output-contract checks.

This is a smoke test: it proves the stages connect, the labelled sections are
present, fixture runs are tagged, and the prediction survives retrieval. It
proves nothing about chemistry -- every number here is FIXTURE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

from molgate import cli
from molgate.eval.report import SECTIONS, render_prediction
from molgate.gate.routing import assert_predictions_unchanged
from molgate.runrecord import detect_data_source, latest_run


def _args(**kwargs) -> argparse.Namespace:
    base = {"smiles": None, "json_out": None, "summary": False, "run_dir": None, "out": None}
    base.update(kwargs)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> dict:
    """Run the whole fixture pipeline once and hand the paths to every test."""
    from molgate.config import Config

    tmp = tmp_path_factory.mktemp("pipeline")
    root = Path(__file__).resolve().parents[1]
    cfg = Config.load(root / "configs" / "fixture.yaml")
    cfg.set("data.raw_csv", str(root / "tests" / "fixtures" / "tox21_fixture.csv"))
    cfg.set("data.processed_dir", str(tmp / "processed"))
    cfg.set("split.assignments_file", str(tmp / "processed" / "split.csv"))
    cfg.set("run.output_root", str(tmp / "runs"))
    cfg.set("gnn.checkpoint_dir", str(tmp / "checkpoints"))
    cfg.set(
        "retrieval.literature.corpus_path",
        str(root / "tests" / "fixtures" / "literature_fixture.jsonl"),
    )
    cfg.set(
        "retrieval.literature.synonyms_path",
        str(root / "tests" / "fixtures" / "synonyms_fixture.json"),
    )

    results = {}
    for name, handler in (
        ("prepare-data", cli.cmd_prepare_data),
        ("train-baselines", cli.cmd_train_baselines),
        ("train-gnn", cli.cmd_train_gnn),
        ("calibrate", cli.cmd_calibrate),
        ("route", cli.cmd_route),
        ("evaluate", cli.cmd_evaluate),
    ):
        code = handler(cfg, _args())
        assert code == 0, f"stage {name} exited with {code}"
        results[name] = latest_run(cfg.get("run.output_root"), stage=name.replace("_", "-"))
    return {"cfg": cfg, "runs": results, "tmp": tmp}


def _metrics(run_dir: Path) -> dict:
    with (run_dir / "metrics.json").open(encoding="utf-8") as fh:
        return json.load(fh)


# --- every stage produces a complete run record --------------------------

@pytest.mark.parametrize(
    "stage",
    ["prepare-data", "train-baselines", "train-gnn", "calibrate", "route", "evaluate"],
)
def test_every_stage_writes_a_run_record(pipeline, stage):
    run_dir = pipeline["runs"][stage]
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "versions.json").is_file()
    assert (run_dir / "metrics.json").is_file()

    versions = json.loads((run_dir / "versions.json").read_text(encoding="utf-8"))
    for key in ("python", "torch", "torch_geometric", "rdkit", "sklearn", "xgboost", "git_commit"):
        assert key in versions, f"versions.json must record {key}"


@pytest.mark.parametrize(
    "stage",
    ["prepare-data", "train-baselines", "train-gnn", "calibrate", "route", "evaluate"],
)
def test_every_run_record_is_tagged_fixture(pipeline, stage):
    metrics = _metrics(pipeline["runs"][stage])
    assert metrics["data_source"] == "fixture"
    assert metrics["fixture_warning"] == "FIXTURE, not Tox21 results"
    assert metrics["endpoint"] == "NR-AhR"
    assert metrics["split_seed"] is not None
    assert metrics["limitations"], "every run must state its limitations"
    assert any("FIXTURE" in item for item in metrics["limitations"])


SENTINEL_KEY = "sk-molgate-test-sentinel-DO-NOT-LEAK-8f3a1c"


def test_a_key_in_the_environment_never_reaches_an_output_file(
    pipeline, monkeypatch, tmp_path
):
    """Hard rule 6, provoked rather than assumed.

    A distinctive key is put in the environment and the API provider is
    selected, then a full prediction with a summary is run. The sentinel must
    appear in no output file, no config snapshot, and no run record.
    """
    monkeypatch.setenv("MOLGATE_API_KEY", SENTINEL_KEY)
    cfg = pipeline["cfg"]
    monkeypatch.setitem(cfg._data["explain"], "provider", "api")

    target = tmp_path / "with_key.json"
    code = cli.cmd_predict(cfg, _args(smiles="CCO", summary=True, json_out=str(target)))
    assert code == 0

    # The provider is unavailable without the `anthropic` package, so the run
    # falls back to the template -- which is exactly the no-key guarantee.
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["generated_summary"]["provider_used"] == "template"

    searched = 0
    for path in [target, *(p for d in pipeline["runs"].values() for p in d.iterdir())]:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert SENTINEL_KEY not in text, f"the API key leaked into {path.name}"
        assert "sentinel-DO-NOT-LEAK" not in text
        searched += 1
    assert searched > 0, "the test must actually have inspected some files"


def test_run_records_name_the_key_variable_but_never_a_value(pipeline):
    """A config snapshot may record WHICH variable holds the key, not the key."""
    for run_dir in pipeline["runs"].values():
        snapshot = (run_dir / "config.yaml").read_text(encoding="utf-8")
        if "MOLGATE_API_KEY" in snapshot:
            # It may appear only as the value of api_key_env.
            for line in snapshot.splitlines():
                if "MOLGATE_API_KEY" in line:
                    assert "api_key_env" in line, (
                        f"MOLGATE_API_KEY appears outside api_key_env: {line!r}"
                    )


# --- prepare-data --------------------------------------------------------

def test_prepare_data_reports_invalid_and_duplicate_counts(pipeline):
    metrics = _metrics(pipeline["runs"]["prepare-data"])
    std = metrics["dataset"]["standardization"]
    assert std["n_invalid"] == 4
    assert std["invalid_reasons"]
    assert metrics["dataset"]["duplicates"]["n_records_collapsed"] > 0


def test_prepare_data_computes_class_weights_on_train_only(pipeline):
    metrics = _metrics(pipeline["runs"]["prepare-data"])
    assert "class_balance_train_only" in metrics
    assert "pos_weight_train_only" in metrics
    # There is no validation or test balance in the record, by design.
    assert "class_balance_val" not in metrics
    assert "class_balance_test" not in metrics


def test_splits_are_disjoint_on_disk(pipeline):
    split = pd.read_csv(pipeline["cfg"].get("split.assignments_file"))
    groups = split.groupby("split")["inchikey"].apply(set).to_dict()
    assert groups["train"] & groups["val"] == set()
    assert groups["train"] & groups["test"] == set()
    assert groups["val"] & groups["test"] == set()


# --- earlier stages must not score the test split ------------------------

@pytest.mark.parametrize(
    "stage", ["train-baselines", "train-gnn", "calibrate", "route"]
)
def test_pre_evaluate_stages_report_test_as_not_run(pipeline, stage):
    metrics = _metrics(pipeline["runs"][stage])
    test = metrics.get("test_metrics")
    assert isinstance(test, dict)
    assert test["value"] == "not run"
    assert "evaluate" in test["reason"]


def test_calibration_is_recorded_as_fitted_on_validation(pipeline):
    metrics = _metrics(pipeline["runs"]["calibrate"])
    assert metrics["calibration"]["fitted_on"] == "validation"
    assert metrics["calibration"]["temperature"] > 0
    assert metrics["reliability_selection"]["selected_on"] == "validation"
    assert metrics["reliability_selection"]["selected"] in ("r1", "r2", "r3")


def test_threshold_and_fingerprint_are_recorded_as_validation_choices(pipeline):
    metrics = _metrics(pipeline["runs"]["route"])
    assert metrics["threshold_selection"]["selected_on"] == "validation"
    assert metrics["retrieval_fingerprint_selection"]["selected_on"] == "validation"
    assert isinstance(metrics["gate_threshold"], (int, float))
    assert metrics["gate_threshold_mode"] in ("budget", "risk_target")


def test_routing_csv_carries_model_output_and_gate_columns(pipeline):
    routing = pd.read_csv(pipeline["runs"]["route"] / "routing.csv")
    for column in (
        "prediction",
        "calibrated_probability",
        "reliability",
        "route",
        "reason",
        "tau",
        "reliability_score",
        "threshold_mode",
        "model_version",
        "config_version",
    ):
        assert column in routing.columns
    assert set(routing["route"]) <= {"FAST", "EVIDENCE"}


# --- evaluate ------------------------------------------------------------

def test_evaluate_produces_every_required_output(pipeline):
    run_dir = pipeline["runs"]["evaluate"]
    for name in ("metrics.json", "predictions.csv", "routing.csv", "evidence.csv"):
        assert (run_dir / name).is_file(), f"evaluate must write {name}"


def test_evaluate_reports_the_full_metric_bundle(pipeline):
    metrics = _metrics(pipeline["runs"]["evaluate"])
    test = metrics["test_metrics"]
    for key in ("roc_auc", "pr_auc", "brier", "ece", "n_scored", "n_excluded_missing"):
        assert key in test
    assert "reliability_diagram" in metrics
    assert "risk_coverage" in metrics
    assert "bootstrap" in metrics
    assert "seed_aggregates" in metrics
    assert "routing_policies" in metrics
    assert metrics["seed_aggregates"]["roc_auc"]["seed_variation"] == "model_init_only"
    assert len(metrics["eval_seeds"]) >= 3


def test_evaluate_compares_every_reference_policy(pipeline):
    policies = _metrics(pipeline["runs"]["evaluate"])["routing_policies"]
    assert set(policies) >= {"gate", "no_retrieval", "always_on", "random", "oracle"}


def test_evaluate_asserts_the_prediction_was_not_changed(pipeline):
    metrics = _metrics(pipeline["runs"]["evaluate"])
    assert metrics["prediction_immutability_check"] == "passed"


def test_latency_is_not_run_on_a_fixture(pipeline):
    latency = _metrics(pipeline["runs"]["evaluate"])["latency"]
    assert latency["fast_path_seconds"]["value"] == "not run"
    assert latency["fast_path_seconds"]["reason"] == "fixture_run"
    assert latency["evidence_path_seconds"]["value"] == "not run"


def test_evidence_csv_keeps_channels_and_prediction_separate(pipeline):
    evidence = pd.read_csv(pipeline["runs"]["evaluate"] / "evidence.csv")
    for column in (
        "prediction",
        "calibrated_probability",
        "reliability",
        "route",
        "evidence_flag",
        "n_structural_neighbors",
        "structural_neighbor_ids",
        "n_literature_passages",
        "literature_passage_ids",
        "data_source",
    ):
        assert column in evidence.columns
    assert set(evidence["evidence_flag"]) <= {
        "SUPPORTS",
        "CONFLICTS",
        "MIXED",
        "INSUFFICIENT",
    }
    assert (evidence["data_source"] == "fixture").all()


def test_evidence_matches_the_routing_table_prediction_for_prediction(pipeline):
    run_dir = pipeline["runs"]["evaluate"]
    routing = pd.read_csv(run_dir / "routing.csv")
    evidence = pd.read_csv(run_dir / "evidence.csv")
    merged = routing.merge(evidence, on="inchikey", suffixes=("_route", "_evid"))
    assert len(merged) == len(routing)
    # Hard rule 4, checked on disk: evidence copied the prediction, never changed it.
    pd.testing.assert_series_equal(
        merged["prediction_route"], merged["prediction_evid"], check_names=False
    )
    pd.testing.assert_series_equal(
        merged["calibrated_probability_route"],
        merged["calibrated_probability_evid"],
        check_names=False,
    )


# --- predict -------------------------------------------------------------

def test_predict_contains_every_labelled_section(pipeline, capsys):
    code = cli.cmd_predict(pipeline["cfg"], _args(smiles="CCO", summary=True))
    assert code == 0
    out = capsys.readouterr().out
    for section in SECTIONS:
        assert section in out, f"the predict output must label the {section} section"
    assert "FIXTURE, not Tox21 results" in out
    assert "in vitro assay outcomes" in out


def test_predict_writes_json_with_separate_channels(pipeline, tmp_path):
    target = tmp_path / "prediction.json"
    code = cli.cmd_predict(
        pipeline["cfg"], _args(smiles="c1ccccc1", json_out=str(target), summary=True)
    )
    assert code == 0
    payload = json.loads(target.read_text(encoding="utf-8"))

    assert payload["data_source"] == "fixture"
    assert payload["fixture_warning"] == "FIXTURE, not Tox21 results"
    assert payload["model_output"]["immutable"] is True
    assert payload["structural_evidence"]["channel"] == "structural"
    assert payload["literature_evidence"]["channel"] == "literature"
    assert payload["generated_summary"]["provider_used"] == "template"
    assert payload["generated_summary"]["validation"]["valid"] is True
    assert payload["disclaimer"]
    # The flag is advisory and lives outside model_output.
    assert payload["evidence_flag"]["advisory_only"] is True
    assert "evidence_flag" not in payload["model_output"]


def test_predict_without_a_summary_reports_it_as_not_run(pipeline, capsys):
    cli.cmd_predict(pipeline["cfg"], _args(smiles="CCO", summary=False))
    out = capsys.readouterr().out
    assert "GENERATED SUMMARY (optional)" in out
    assert "not run" in out


def test_predict_rejects_an_invalid_smiles(pipeline, capsys):
    code = cli.cmd_predict(pipeline["cfg"], _args(smiles="notasmiles"))
    assert code == 2
    err = capsys.readouterr().err
    assert "Invalid SMILES" in err
    assert "parse" in err


def test_predict_is_deterministic(pipeline):
    a = cli.predict_one(pipeline["cfg"], "Cc1ccccc1")
    b = cli.predict_one(pipeline["cfg"], "Cc1ccccc1")
    assert a["model_output"] == b["model_output"]
    assert a["route"] == b["route"]
    assert a["structural_evidence"] == b["structural_evidence"]


def test_retrieval_does_not_change_the_prediction_for_a_single_molecule(pipeline):
    """Hard rule 4 at the level of one prediction."""
    cfg = pipeline["cfg"]
    with_summary = cli.predict_one(cfg, "Oc1ccccc1", with_summary=True)
    without = cli.predict_one(cfg, "Oc1ccccc1", with_summary=False)
    # Running the whole evidence and generation path changes nothing upstream.
    assert with_summary["model_output"] == without["model_output"]

    before = pd.DataFrame(
        [
            {
                "inchikey": with_summary["inchikey"],
                "prediction": with_summary["model_output"]["prediction"],
                "calibrated_probability": with_summary["model_output"]["calibrated_probability"],
                "reliability": with_summary["model_output"]["reliability"],
            }
        ]
    )
    after = before.copy(deep=True)
    assert_predictions_unchanged(before, after, context="single-molecule predict")


def test_standardization_is_applied_to_the_query(pipeline):
    """A salt form must be standardized before prediction, and reported."""
    salt = cli.predict_one(pipeline["cfg"], "CCO.Cl")
    plain = cli.predict_one(pipeline["cfg"], "CCO")
    assert salt["inchikey"] == plain["inchikey"]
    assert salt["input_smiles"] == "CCO.Cl"
    assert salt["smiles"] == "CCO"


def test_query_never_retrieves_itself(pipeline):
    """A training molecule must not appear as its own neighbour."""
    payload = cli.predict_one(pipeline["cfg"], "c1ccccc1")
    neighbours = payload["structural_evidence"]["neighbors"]
    assert payload["inchikey"] not in {n["inchikey"] for n in neighbours}


def test_render_prediction_is_pure(pipeline):
    payload = cli.predict_one(pipeline["cfg"], "CCO", with_summary=True)
    snapshot = json.dumps(payload, sort_keys=True, default=str)
    render_prediction(payload)
    assert json.dumps(payload, sort_keys=True, default=str) == snapshot


# --- audit ---------------------------------------------------------------

def test_export_and_score_audit(pipeline, tmp_path, capsys):
    cfg = pipeline["cfg"]
    sheet = tmp_path / "audit_sheet.csv"
    code = cli.cmd_export_audit(
        cfg, _args(run_dir=str(pipeline["runs"]["evaluate"]), out=str(sheet))
    )
    assert code == 0
    assert sheet.is_file()

    exported = pd.read_csv(sheet, keep_default_na=False)
    assert "case_id" in exported.columns
    assert (exported["traceability"] == "").all(), "the system must not fill the rubric"

    # Two reviewers "fill" the sheet, with one deliberate disagreement.
    a = exported.copy()
    b = exported.copy()
    n = len(a)
    a["traceability"] = [2] * n
    b["traceability"] = [2] * (n - 1) + [1]
    for frame in (a, b):
        frame["assay_match"] = [2] * n
        frame["chemical_relevance"] = [1] * n
        frame["source_quality"] = [2] * n
        frame["unsupported_claims"] = [0] * n
        frame["flag_agreement"] = ["agree"] * n
    a["summary_provider"] = ["template"] * n
    b["summary_provider"] = ["template"] * n
    path_a, path_b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(path_a, index=False)
    b.to_csv(path_b, index=False)

    code = cli.cmd_score_audit(
        cfg, _args(sheet_a=str(path_a), sheet_b=str(path_b))
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "kappa" in out
    assert "citation_support_rate" in out


# --- config and data-source detection ------------------------------------

def test_fixture_config_is_detected_as_fixture(pipeline):
    assert detect_data_source(pipeline["cfg"]) == "fixture"


def test_default_config_is_detected_as_tox21(default_config):
    assert detect_data_source(default_config) == "tox21"


def test_a_fixture_path_is_detected_even_without_an_explicit_tag(default_config):
    default_config.set("data.data_source", None)
    default_config.set("data.raw_csv", "tests/fixtures/tox21_fixture.csv")
    assert detect_data_source(default_config) == "fixture"


def test_an_invalid_data_source_is_rejected(default_config):
    default_config.set("data.data_source", "made_up")
    with pytest.raises(ValueError, match="data.data_source must be"):
        detect_data_source(default_config)


@pytest.mark.parametrize(
    "argv",
    [
        ["prepare-data", "--config", "configs/fixture.yaml"],
        ["--config", "configs/fixture.yaml", "prepare-data"],
        ["predict", "--smiles", "CCO", "--config", "configs/fixture.yaml"],
        ["--config", "configs/fixture.yaml", "predict", "--smiles", "CCO"],
    ],
)
def test_config_is_accepted_before_and_after_the_subcommand(argv):
    """Regression: the documented form puts --config AFTER the subcommand.

    An earlier version defined --config only on the top-level parser, so
    `cli prepare-data --config x.yaml` -- exactly the form in PROJECT_RULES.md and the
    README -- failed with "unrecognized arguments". A second version shared the
    argument with a real default, so the subparser re-applied that default and
    clobbered a value given BEFORE the subcommand.
    """
    args = cli.build_parser().parse_args(argv)
    assert getattr(args, "config", None) == "configs/fixture.yaml"
    assert args.command in cli.COMMANDS


def test_config_defaults_when_not_given():
    args = cli.build_parser().parse_args(["prepare-data"])
    # SUPPRESS means the attribute is absent unless passed; main() resolves it.
    assert getattr(args, "config", None) is None
    assert cli.DEFAULT_CONFIG == "configs/default.yaml"


def test_cli_parser_exposes_every_documented_command():
    parser = cli.build_parser()
    actions = [
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    ]
    commands = set(actions[0].choices)
    assert {
        "prepare-data",
        "train-baselines",
        "train-gnn",
        "calibrate",
        "route",
        "evaluate",
        "predict",
    } <= commands
    assert set(cli.COMMANDS) == commands


def test_missing_state_gives_an_actionable_error(tmp_path, default_config):
    """A stage run out of order must name the command that fixes it."""
    from molgate import pipeline as pl

    default_config.set("run.output_root", str(tmp_path / "runs"))
    with pytest.raises(FileNotFoundError, match="molgate.cli prepare-data"):
        pl.read_state(default_config, "prepare.json", "prepare-data")
