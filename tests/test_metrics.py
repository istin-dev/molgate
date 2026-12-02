"""Masked metrics, one-class handling, ECE on a known case, bootstrap seeding."""

from __future__ import annotations

import numpy as np
import pytest

from molgate.eval.bootstrap import aggregate_over_seeds, bootstrap_metric
from molgate.eval.metrics import (
    aurc,
    brier,
    expected_calibration_error,
    pr_auc,
    predictive_metrics,
    reliability_diagram,
    risk_coverage_curve,
    roc_auc,
)


# --- one-class and empty splits are `unavailable`, never 0 ---------------

def test_roc_auc_unavailable_on_one_class_split():
    out = roc_auc([1.0, 1.0, 1.0], [0.9, 0.8, 0.7])
    assert isinstance(out, dict)
    assert out["value"] == "unavailable"
    assert "one-class" in out["reason"]


def test_pr_auc_unavailable_on_one_class_split():
    out = pr_auc([0.0, 0.0], [0.2, 0.3])
    assert out["value"] == "unavailable"
    assert "one-class" in out["reason"]


def test_metrics_unavailable_when_nothing_is_observed():
    y = np.array([1.0, 0.0, 1.0])
    p = np.array([0.9, 0.1, 0.8])
    mask = np.array([False, False, False])
    assert roc_auc(y, p, mask)["value"] == "unavailable"
    assert pr_auc(y, p, mask)["value"] == "unavailable"
    assert brier(y, p, mask)["value"] == "unavailable"


def test_roc_auc_is_computed_when_both_classes_present():
    out = roc_auc([0.0, 0.0, 1.0, 1.0], [0.1, 0.2, 0.8, 0.9])
    assert out == pytest.approx(1.0)


# --- masking: missing labels never count ---------------------------------

def test_mask_excludes_missing_and_counts_them():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.9, 0.1, 0.2, 0.8])
    mask = np.array([True, True, False, False])
    out = predictive_metrics(y, p, mask)
    assert out["n_total"] == 4
    assert out["n_scored"] == 2
    assert out["n_excluded_missing"] == 2
    # Only the two well-predicted molecules were scored.
    assert out["roc_auc"] == pytest.approx(1.0)


def test_nan_labels_are_treated_as_missing_even_without_a_mask():
    y = np.array([1.0, np.nan, 0.0])
    p = np.array([0.9, 0.5, 0.1])
    out = predictive_metrics(y, p, None)
    assert out["n_scored"] == 2
    assert out["n_excluded_missing"] == 1


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError, match="same shape"):
        roc_auc([1.0, 0.0], [0.5])
    with pytest.raises(ValueError, match="does not match"):
        roc_auc([1.0, 0.0], [0.5, 0.5], [True])


# --- ECE on a hand-computable case ---------------------------------------

def test_ece_is_zero_for_perfectly_calibrated_toy_case():
    # Confidence 1.0 and always correct -> |acc - conf| = 0 in the only bin.
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([1.0, 1.0, 0.0, 0.0])
    out = expected_calibration_error(y, p, n_bins=5)
    assert out["value"] == pytest.approx(0.0)
    assert out["n_populated_bins"] == 1
    assert out["n_scored"] == 4


def test_ece_equals_the_hand_computed_gap():
    # Four predictions, all with confidence 0.9, half of them wrong.
    # Accuracy in the single populated bin = 0.5, mean confidence = 0.9,
    # so ECE = |0.5 - 0.9| = 0.4.
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.9, 0.9, 0.9, 0.9])
    out = expected_calibration_error(y, p, n_bins=5)
    assert out["value"] == pytest.approx(0.4)
    assert out["n_populated_bins"] == 1
    bin_record = out["bins"][0]
    assert bin_record["accuracy"] == pytest.approx(0.5)
    assert bin_record["mean_confidence"] == pytest.approx(0.9)


def test_ece_records_its_bin_count():
    y = np.array([1.0, 0.0])
    p = np.array([0.8, 0.3])
    out = expected_calibration_error(y, p, n_bins=15)
    assert out["n_bins"] == 15


def test_ece_rejects_a_nonsense_bin_count():
    with pytest.raises(ValueError, match="n_bins must be >= 1"):
        expected_calibration_error([1.0], [0.9], n_bins=0)


def test_reliability_diagram_reports_points_and_exclusions():
    y = np.array([1.0, 0.0, np.nan])
    p = np.array([0.9, 0.2, 0.5])
    out = reliability_diagram(y, p, n_bins=5)
    assert out["n_scored"] == 2
    assert out["n_excluded_missing"] == 1
    assert len(out["points"]) >= 1


# --- risk-coverage and AURC ----------------------------------------------

def test_risk_coverage_is_monotone_for_a_perfect_ranker():
    # Reliability perfectly ranks correct predictions above wrong ones, so risk
    # is 0 at low coverage and rises only when the errors are admitted.
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.95, 0.9, 0.9, 0.95])  # last two are wrong
    reliability = np.array([1.0, 0.9, 0.2, 0.1])
    out = risk_coverage_curve(y, p, reliability, n_points=4)
    risks = [point["risk"] for point in out["points"]]
    assert risks[0] == pytest.approx(0.0)
    assert risks[-1] == pytest.approx(0.5)
    assert risks == sorted(risks)


def test_aurc_is_lower_for_a_better_ranker():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.95, 0.9, 0.9, 0.95])
    good = np.array([1.0, 0.9, 0.2, 0.1])
    bad = np.array([0.1, 0.2, 0.9, 1.0])
    assert aurc(y, p, good) < aurc(y, p, bad)


def test_risk_coverage_rejects_mismatched_reliability():
    with pytest.raises(ValueError, match="reliability has"):
        risk_coverage_curve([1.0, 0.0], [0.9, 0.1], [0.5])


# --- bootstrap reproducibility -------------------------------------------

def test_bootstrap_is_reproducible_with_a_seed():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=60).astype(float)
    p = rng.random(60)
    a = bootstrap_metric(roc_auc, y, p, resamples=100, seed=123)
    b = bootstrap_metric(roc_auc, y, p, resamples=100, seed=123)
    assert a["ci"] == b["ci"]
    assert a["bootstrap_mean"] == pytest.approx(b["bootstrap_mean"])


def test_bootstrap_differs_with_a_different_seed():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=60).astype(float)
    p = rng.random(60)
    a = bootstrap_metric(roc_auc, y, p, resamples=100, seed=1)
    b = bootstrap_metric(roc_auc, y, p, resamples=100, seed=2)
    assert a["ci"]["lower"] != b["ci"]["lower"]


def test_bootstrap_reports_undefined_resamples_rather_than_zero():
    # A one-class input makes ROC-AUC undefined in every resample.
    y = np.ones(20)
    p = np.linspace(0, 1, 20)
    out = bootstrap_metric(roc_auc, y, p, resamples=20, seed=0)
    assert out["ci"]["value"] == "unavailable"
    assert out["n_undefined_resamples"] == 20


def test_bootstrap_validates_its_arguments():
    with pytest.raises(ValueError, match="resamples must be >= 1"):
        bootstrap_metric(roc_auc, [1.0, 0.0], [0.9, 0.1], resamples=0)
    with pytest.raises(ValueError, match="confidence_level must be"):
        bootstrap_metric(roc_auc, [1.0, 0.0], [0.9, 0.1], confidence_level=1.5)


def test_seed_aggregate_labels_what_varies():
    out = aggregate_over_seeds({1: 0.7, 2: 0.8, 3: 0.9}, metric_path="test.roc_auc")
    assert out["mean"] == pytest.approx(0.8)
    assert out["n_seeds"] == 3
    assert out["seed_variation"] == "model_init_only"
    assert "initialisation" in out["note"]


def test_seed_aggregate_handles_all_unavailable():
    out = aggregate_over_seeds({1: {"value": "unavailable", "reason": "one-class"}})
    assert out["value"] == "unavailable"
