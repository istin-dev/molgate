"""Threshold selection, routing determinism, immutability, reference policies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from molgate.gate.metrics import (
    compare_policies,
    policy_always_on,
    policy_no_retrieval,
    policy_oracle,
    policy_random,
    random_policy_metrics,
    routing_metrics,
)
from molgate.gate.routing import (
    EVIDENCE,
    FAST,
    assert_predictions_unchanged,
    build_routing_table,
    prediction_fingerprint,
    route_many,
    route_one,
)
from molgate.gate.threshold import (
    clopper_pearson_upper,
    select_threshold,
    threshold_by_budget,
    threshold_by_risk_target,
)


# --- Clopper-Pearson ------------------------------------------------------

def test_clopper_pearson_upper_bounds_are_sane():
    # No errors in many trials still leaves a non-trivial upper bound.
    bound = clopper_pearson_upper(0, 100, 0.95)
    assert 0.0 < bound < 0.05
    # All errors gives the trivial bound.
    assert clopper_pearson_upper(10, 10, 0.95) == 1.0
    # No data is the conservative answer.
    assert clopper_pearson_upper(0, 0, 0.95) == 1.0
    # More data tightens the bound.
    assert clopper_pearson_upper(0, 1000, 0.95) < clopper_pearson_upper(0, 10, 0.95)


def test_clopper_pearson_validates_arguments():
    with pytest.raises(ValueError, match="confidence_level"):
        clopper_pearson_upper(1, 10, 1.0)
    with pytest.raises(ValueError, match="n_errors must be"):
        clopper_pearson_upper(11, 10, 0.95)


# --- budget mode ----------------------------------------------------------

def test_budget_mode_targets_the_requested_retrieval_rate():
    """rho_target is the RETRIEVAL rate, so tau is its quantile (DEVIATIONS D-13)."""
    reliability = np.linspace(0.0, 1.0, 101)
    out = threshold_by_budget(reliability, rho_target=0.3)
    assert out.mode_used == "budget"
    assert out.tau == pytest.approx(0.3, abs=0.02)
    assert out.achieved_retrieval_rate == pytest.approx(0.3, abs=0.02)
    # And routing with this tau really does route about 30%.
    routes, _ = route_many(reliability, out.tau_value)
    assert (routes == EVIDENCE).mean() == pytest.approx(0.3, abs=0.02)


@pytest.mark.parametrize("rho", [0.1, 0.25, 0.5, 0.75])
def test_budget_mode_matches_its_target_across_rates(rho):
    rng = np.random.default_rng(0)
    reliability = rng.random(500)
    out = threshold_by_budget(reliability, rho_target=rho)
    routes, _ = route_many(reliability, out.tau_value)
    assert (routes == EVIDENCE).mean() == pytest.approx(rho, abs=0.03)


def test_budget_mode_validates_rho():
    with pytest.raises(ValueError, match="rho_target must be in"):
        threshold_by_budget(np.array([0.5]), rho_target=1.5)


def test_budget_mode_is_unavailable_with_no_data():
    out = threshold_by_budget(np.array([]), rho_target=0.3)
    assert isinstance(out.tau, dict)
    assert out.tau["value"] == "unavailable"


# --- risk-target mode ----------------------------------------------------

def test_risk_target_finds_a_threshold_when_feasible():
    # 200 molecules; the most reliable 100 are all correct.
    reliability = np.concatenate([np.linspace(0.5, 0.7, 100), np.linspace(0.8, 1.0, 100)])
    errors = np.concatenate([np.ones(100), np.zeros(100)])
    out = threshold_by_risk_target(reliability, errors, alpha=0.1, confidence_level=0.95)
    assert not isinstance(out.tau, dict), out.tau
    assert out.mode_used == "risk_target"
    # The guarantee is on the BOUND, not on the raw error count: the smallest
    # qualifying tau keeps the largest fast path, so it may admit a few errors
    # as long as the Clopper-Pearson upper bound still clears alpha.
    assert out.fast_path_error_upper_bound <= 0.1
    assert out.fast_path_n > 100, "the smallest qualifying tau maximises coverage"
    observed_rate = out.fast_path_errors / out.fast_path_n
    assert observed_rate <= out.fast_path_error_upper_bound


def test_risk_target_reports_infeasibility_rather_than_guessing():
    # Every molecule is wrong, so no threshold can bound error below alpha.
    reliability = np.linspace(0.1, 0.9, 20)
    errors = np.ones(20)
    out = threshold_by_risk_target(reliability, errors, alpha=0.05)
    assert isinstance(out.tau, dict)
    assert "risk_target_infeasible" in out.tau["reason"]


def test_risk_target_falls_back_to_budget_and_records_both_modes():
    reliability = np.linspace(0.1, 0.9, 20)
    errors = np.ones(20)
    out = select_threshold(
        reliability,
        errors,
        mode="risk_target",
        rho_target=0.25,
        alpha=0.05,
        infeasible_fallback="budget",
    )
    assert out.mode_requested == "risk_target"
    assert out.mode_used == "budget"
    assert not isinstance(out.tau, dict)
    assert "fell back to budget mode" in out.note
    assert "risk_target_infeasible" in out.note


def test_tau_value_raises_when_unavailable():
    out = threshold_by_budget(np.array([]), rho_target=0.3)
    with pytest.raises(ValueError, match="tau is unavailable"):
        _ = out.tau_value


def test_threshold_selection_never_sees_test_data(fixture_config, monkeypatch):
    """tau selection is a pure function of the arrays it is handed.

    The guard is structural: `select_threshold` has no access to a dataset, a
    split, or a config path to the test frame. This test documents that by
    asserting the signature takes arrays only.
    """
    import inspect

    params = set(inspect.signature(select_threshold).parameters)
    assert "reliability" in params and "errors" in params
    # There is no way to pass a frame, a split name, or a dataset.
    forbidden = {"frame", "dataset", "split", "test", "test_frame", "cfg", "config"}
    assert params & forbidden == set()


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="gate.mode must be one of"):
        select_threshold(np.array([0.5]), np.array([0.0]), mode="magic", rho_target=0.3, alpha=0.1)


# --- routing --------------------------------------------------------------

def test_route_one_is_deterministic():
    a = route_one(0.8, 0.5)
    b = route_one(0.8, 0.5)
    assert a == b
    assert a.route == FAST
    assert route_one(0.4, 0.5).route == EVIDENCE
    # Exactly at tau is FAST, per the definition r >= tau.
    assert route_one(0.5, 0.5).route == FAST


def test_route_many_matches_route_one():
    reliability = np.array([0.1, 0.5, 0.9])
    routes, reasons = route_many(reliability, 0.5)
    assert list(routes) == [EVIDENCE, FAST, FAST]
    assert len(reasons) == 3
    for r, expected in zip(reliability, routes):
        assert route_one(float(r), 0.5).route == expected


def test_route_many_rejects_a_non_finite_tau():
    with pytest.raises(ValueError, match="tau must be finite"):
        route_many(np.array([0.5]), float("nan"))


def _table() -> pd.DataFrame:
    return build_routing_table(
        inchikeys=["A-FIXTURE-N", "B-FIXTURE-N", "C-FIXTURE-N"],
        smiles=["CCO", "c1ccccc1", "Cc1ccccc1"],
        predictions=np.array([1, 0, 1]),
        calibrated_probabilities=np.array([0.91, 0.12, 0.55]),
        reliability=np.array([0.91, 0.88, 0.55]),
        tau=0.8,
        reliability_score_name="r1",
        threshold_mode="budget",
        model_version="gin-L2-H32-mc_dropout",
        config_version="fixture.yaml",
    )


def test_routing_table_stores_model_output_unchanged():
    frame = _table()
    assert list(frame["prediction"]) == [1, 0, 1]
    assert frame["calibrated_probability"].tolist() == pytest.approx([0.91, 0.12, 0.55])
    assert frame["reliability"].tolist() == pytest.approx([0.91, 0.88, 0.55])
    assert list(frame["route"]) == [FAST, FAST, EVIDENCE]
    for column in ("tau", "reliability_score", "threshold_mode", "model_version", "config_version"):
        assert column in frame.columns


def test_routing_table_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="entries but there are"):
        build_routing_table(
            inchikeys=["A", "B"],
            smiles=["CCO"],
            predictions=np.array([1, 0]),
            calibrated_probabilities=np.array([0.5, 0.5]),
            reliability=np.array([0.5, 0.5]),
            tau=0.5,
            reliability_score_name="r1",
            threshold_mode="budget",
            model_version="v",
            config_version="c",
        )


# --- hard rule 4: retrieval never changes the prediction -----------------

def test_adding_evidence_columns_leaves_the_prediction_identical():
    before = _table()
    after = before.copy(deep=True)
    # Simulate everything retrieval is allowed to do: add its own columns.
    after["evidence_flag"] = ["SUPPORTS", "CONFLICTS", "INSUFFICIENT"]
    after["structural_neighbor_ids"] = ["X|Y", "Z", ""]
    after["literature_passage_ids"] = ["FIXP0001", "", ""]
    after["generated_summary"] = ["text", "text", "text"]

    assert_predictions_unchanged(before, after, context="retrieval")
    assert prediction_fingerprint(before) == prediction_fingerprint(after)


def test_a_changed_prediction_is_detected():
    before = _table()
    after = before.copy(deep=True)
    after.loc[0, "prediction"] = 0  # a relabel, which must never happen
    with pytest.raises(AssertionError, match="hard rule 4"):
        assert_predictions_unchanged(before, after, context="retrieval")


def test_a_changed_probability_is_detected():
    before = _table()
    after = before.copy(deep=True)
    after.loc[1, "calibrated_probability"] = 0.99
    with pytest.raises(AssertionError, match="stored prediction changed"):
        assert_predictions_unchanged(before, after)


def test_a_changed_reliability_is_detected():
    before = _table()
    after = before.copy(deep=True)
    after.loc[2, "reliability"] = 0.01
    with pytest.raises(AssertionError):
        assert_predictions_unchanged(before, after)


def test_fingerprint_requires_the_model_output_columns():
    with pytest.raises(ValueError, match="missing model-output column"):
        prediction_fingerprint(pd.DataFrame({"inchikey": ["A"]}))


# --- routing metrics -----------------------------------------------------

def test_routing_metrics_on_a_hand_computed_case():
    # 10 molecules; 4 errors. The gate routes 4, catching 3 of the errors.
    routes = np.array([FAST] * 6 + [EVIDENCE] * 4, dtype=object)
    errors = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 0], dtype=float)
    out = routing_metrics(routes, errors)

    assert out["n_scored"] == 10
    assert out["n_fast"] == 6
    assert out["n_evidence"] == 4
    assert out["n_errors"] == 4
    assert out["coverage"] == pytest.approx(0.6)
    assert out["retrieval_rate"] == pytest.approx(0.4)
    assert out["fast_path_selective_risk"] == pytest.approx(1 / 6)
    assert out["error_capture"] == pytest.approx(3 / 4)
    # enrichment = (3/4) / (4/10)
    assert out["error_enrichment"] == pytest.approx(0.75 / 0.4)


def test_routing_metrics_excludes_unlabelled_and_counts_them():
    routes = np.array([FAST, FAST, EVIDENCE, EVIDENCE], dtype=object)
    errors = np.array([0.0, 1.0, 1.0, 0.0])
    mask = np.array([True, True, True, False])
    out = routing_metrics(routes, errors, mask)
    assert out["n_scored"] == 3
    assert out["n_excluded_unlabelled"] == 1


def test_routing_metrics_rejects_unknown_route_values():
    with pytest.raises(ValueError, match="unexpected values"):
        routing_metrics(np.array(["MAYBE"], dtype=object), np.array([0.0]))


def test_no_retrieval_policy_captures_nothing():
    errors = np.array([0, 1, 0, 1], dtype=float)
    out = routing_metrics(policy_no_retrieval(4), errors, policy_name="no_retrieval")
    assert out["retrieval_rate"] == 0.0
    assert out["coverage"] == 1.0
    assert out["fast_path_selective_risk"] == pytest.approx(0.5)
    # Nothing was routed, so enrichment is undefined rather than zero.
    assert out["error_enrichment"]["value"] == "unavailable"
    assert out["error_capture"] == pytest.approx(0.0)


def test_always_on_policy_captures_everything():
    errors = np.array([0, 1, 0, 1], dtype=float)
    out = routing_metrics(policy_always_on(4), errors, policy_name="always_on")
    assert out["retrieval_rate"] == 1.0
    assert out["error_capture"] == pytest.approx(1.0)
    assert out["error_enrichment"] == pytest.approx(1.0)
    # The fast path is empty, so selective risk is undefined.
    assert out["fast_path_selective_risk"]["value"] == "unavailable"


def test_oracle_policy_routes_exactly_the_errors():
    errors = np.array([0, 1, 0, 1, 1], dtype=float)
    routes = policy_oracle(errors)
    assert list(routes) == [FAST, EVIDENCE, FAST, EVIDENCE, EVIDENCE]
    out = routing_metrics(routes, errors, policy_name="oracle")
    assert out["error_capture"] == pytest.approx(1.0)
    assert out["fast_path_selective_risk"] == pytest.approx(0.0)
    assert out["retrieval_rate"] == pytest.approx(0.6)


def test_random_policy_matches_the_requested_rate_and_is_seeded():
    a = policy_random(100, 0.3, seed=5)
    b = policy_random(100, 0.3, seed=5)
    c = policy_random(100, 0.3, seed=6)
    assert list(a) == list(b)
    assert (a == EVIDENCE).sum() == 30
    assert list(a) != list(c)


def test_random_policy_validates_its_rate():
    with pytest.raises(ValueError, match="retrieval_rate must be in"):
        policy_random(10, 1.4, seed=0)


def test_random_policy_metrics_reports_mean_and_sd():
    rng = np.random.default_rng(0)
    errors = (rng.random(200) < 0.2).astype(float)
    out = random_policy_metrics(errors, 0.3, repeats=10, seed=0)
    assert out["repeats"] == 10
    assert "mean" in out["error_capture"]
    assert "sd" in out["error_capture"]
    # Random routing captures errors at about the retrieval rate.
    assert out["error_capture"]["mean"] == pytest.approx(0.3, abs=0.12)
    # Enrichment for random routing is about 1.
    assert out["error_enrichment"]["mean"] == pytest.approx(1.0, abs=0.35)


def test_compare_policies_matches_the_random_rate_to_the_gate():
    routes = np.array([FAST] * 7 + [EVIDENCE] * 3, dtype=object)
    errors = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0], dtype=float)
    out = compare_policies(routes, errors, random_repeats=5, seed=1)
    assert set(out) >= {"gate", "no_retrieval", "always_on", "random", "oracle"}
    assert out["random"]["matched_retrieval_rate"] == pytest.approx(
        out["gate"]["retrieval_rate"]
    )
    # The oracle is an upper bound on error capture.
    assert out["oracle"]["error_capture"] >= out["gate"]["error_capture"]
