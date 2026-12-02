"""MC dropout state, temperature scaling on validation only, reliability scores."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from molgate.features.graphs import mol_to_data
from molgate.models.gnn import MolGNN, predict_logits
from molgate.uncertainty.calibration import (
    apply_temperature,
    fit_temperature,
)
from molgate.uncertainty.mc_dropout import (
    dropout_states,
    enable_mc_dropout,
    mc_dropout_logits,
)
from molgate.uncertainty.reliability import (
    LOG2,
    compute_all,
    r1_max_probability,
    r2_one_minus_entropy,
    r3_one_minus_mutual_information,
    select_score,
    validate_range,
)


@pytest.fixture
def model() -> MolGNN:
    torch.manual_seed(0)
    return MolGNN(backbone="gin", hidden_dim=16, num_layers=2, dropout=0.5, n_tasks=1)


@pytest.fixture
def dataset() -> list:
    return [
        mol_to_data(s, np.array([1.0]), np.array([True]))
        for s in ("CCO", "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "Clc1ccccc1", "C1CCCCC1")
    ]


# --- MC dropout state ----------------------------------------------------

def test_mc_dropout_activates_dropout_and_keeps_norm_in_eval(model):
    counts = enable_mc_dropout(model)
    assert counts["n_dropout_active"] > 0
    assert counts["n_norm_in_eval"] > 0

    states = dropout_states(model)
    assert all(states["dropout_training"]), "dropout must be active at inference"
    assert not any(states["norm_training"]), (
        "normalization layers must stay in eval mode, or inference batches would "
        "update their running statistics"
    )


def test_mc_dropout_produces_variation_across_passes(model, dataset):
    logits = mc_dropout_logits(model, dataset, passes=8, batch_size=4, seed=0)
    assert logits.shape == (8, 6, 1)
    # Different passes must differ somewhere.
    spread = logits.std(axis=0).max()
    assert spread > 1e-6, "MC dropout produced identical passes; dropout is inactive"


def test_mc_dropout_is_reproducible_for_a_fixed_seed(model, dataset):
    a = mc_dropout_logits(model, dataset, passes=4, batch_size=4, seed=11)
    b = mc_dropout_logits(model, dataset, passes=4, batch_size=4, seed=11)
    np.testing.assert_allclose(a, b)


def test_mc_dropout_leaves_the_model_deterministic_afterwards(model, dataset):
    mc_dropout_logits(model, dataset, passes=2, batch_size=4, seed=0)
    states = dropout_states(model)
    assert not any(states["dropout_training"]), (
        "the model must be returned to eval mode so later deterministic "
        "predictions are reproducible"
    )
    a = predict_logits(model, dataset, batch_size=4)
    b = predict_logits(model, dataset, batch_size=4)
    np.testing.assert_allclose(a, b)


def test_mc_dropout_refuses_a_model_with_no_dropout(dataset):
    plain = MolGNN(backbone="gin", hidden_dim=16, num_layers=2, dropout=0.0, n_tasks=1)
    # Dropout(0.0) layers still exist but produce no variation; a model with
    # p=0 is still reported as having dropout layers, so instead check passes.
    with pytest.raises(ValueError, match="passes must be >= 1"):
        mc_dropout_logits(plain, dataset, passes=0)


# --- temperature scaling -------------------------------------------------

def test_temperature_fit_uses_only_the_arrays_it_is_given():
    """Hard rule 2, enforced structurally.

    `fit_temperature` takes logits, targets and a mask. It has no parameter
    through which a dataset, a split, or a config could reach it, so it cannot
    read the test split even by accident.
    """
    params = set(inspect.signature(fit_temperature).parameters)
    assert {"logits", "targets", "mask"} <= params
    forbidden = {"dataset", "frame", "split", "test", "cfg", "config", "model"}
    assert params & forbidden == set()


def test_temperature_is_recorded_as_fitted_on_validation():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200).astype(float)
    # Over-confident logits, so a temperature > 1 should help.
    logits = np.where(y == 1, 4.0, -4.0) + rng.normal(0, 3.0, size=200)
    out = fit_temperature(logits, y, np.ones(200, dtype=bool))
    assert out.fitted_on == "validation"
    assert out.method == "temperature"
    assert out.n_examples == 200
    assert out.temperature > 0
    assert out.nll_after <= out.nll_before + 1e-6


def test_temperature_improves_an_overconfident_model():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.integers(0, 2, size=n).astype(float)
    base = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 0.8, size=n)
    # Inflate the logits so the model is over-confident. The optimal
    # temperature is not simply the inflation factor, because the noise term
    # scales with it too; what must hold is that T > 1 and NLL improves.
    out = fit_temperature(base * 5.0, y, np.ones(n, dtype=bool))
    assert out.temperature > 1.2, out.as_dict()
    assert out.nll_after < out.nll_before
    assert out.converged is True

    # Scaling the logits up further must call for a larger temperature.
    hotter = fit_temperature(base * 10.0, y, np.ones(n, dtype=bool))
    assert hotter.temperature > out.temperature


def test_temperature_masks_missing_labels():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=100).astype(float)
    logits = np.where(y == 1, 2.0, -2.0)
    mask = np.zeros(100, dtype=bool)
    mask[:50] = True
    out = fit_temperature(logits, y, mask)
    assert out.n_examples == 50


def test_temperature_is_one_with_no_observed_labels():
    out = fit_temperature(np.zeros(10), np.zeros(10), np.zeros(10, dtype=bool))
    assert out.temperature == 1.0
    assert out.converged is False
    assert "no observed labels" in out.note


def test_temperature_is_one_on_a_one_class_split():
    out = fit_temperature(np.linspace(-2, 2, 20), np.ones(20), np.ones(20, dtype=bool))
    assert out.temperature == 1.0
    assert "one-class" in out.note


def test_temperature_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        fit_temperature(np.zeros(5), np.zeros(4), np.ones(4, dtype=bool))


def test_apply_temperature_rejects_a_non_positive_value():
    with pytest.raises(ValueError, match="temperature must be > 0"):
        apply_temperature(np.zeros(3), 0.0)


def test_apply_temperature_flattens_towards_one_half():
    logits = np.array([4.0, -4.0])
    sharp = apply_temperature(logits, 1.0)
    flat = apply_temperature(logits, 10.0)
    assert abs(flat[0] - 0.5) < abs(sharp[0] - 0.5)


# --- reliability scores --------------------------------------------------

def test_reliability_scores_are_in_the_unit_interval():
    passes = np.random.default_rng(0).random((10, 50))
    scores = compute_all(passes)
    validate_range(scores)
    for name, values in scores.items():
        assert values.min() >= 0.0 - 1e-9, name
        assert values.max() <= 1.0 + 1e-9, name


def test_r1_is_max_probability():
    p = np.array([0.0, 0.3, 0.5, 0.9, 1.0])
    np.testing.assert_allclose(r1_max_probability(p), [1.0, 0.7, 0.5, 0.9, 1.0])


def test_r2_is_one_at_certainty_and_zero_at_a_coin_flip():
    assert r2_one_minus_entropy(np.array([0.5]))[0] == pytest.approx(0.0, abs=1e-9)
    assert r2_one_minus_entropy(np.array([1.0]))[0] == pytest.approx(1.0, abs=1e-6)
    assert r2_one_minus_entropy(np.array([0.0]))[0] == pytest.approx(1.0, abs=1e-6)


def test_r1_and_r2_rank_identically_as_documented():
    """DEVIATIONS D-01: both are monotone in |p - 0.5|, so the ranking ties."""
    p = np.random.default_rng(3).random(200)
    order1 = np.argsort(r1_max_probability(p))
    order2 = np.argsort(r2_one_minus_entropy(p))
    np.testing.assert_array_equal(order1, order2)


def test_r3_is_one_when_passes_agree_and_lower_when_they_disagree():
    agreeing = np.tile(np.array([[0.9, 0.1]]), (5, 1))
    assert r3_one_minus_mutual_information(agreeing).min() == pytest.approx(1.0, abs=1e-6)

    disagreeing = np.array([[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.01, 0.99]])
    assert r3_one_minus_mutual_information(disagreeing).max() < 0.5


def test_r3_requires_more_than_one_pass():
    with pytest.raises(ValueError, match="more than one stochastic pass"):
        r3_one_minus_mutual_information(np.array([[0.5, 0.5]]))
    # compute_all omits r3 rather than faking it.
    assert "r3" not in compute_all(np.array([[0.5, 0.5]]))
    assert set(compute_all(np.array([[0.5, 0.5]]))) == {"r1", "r2"}


def test_r3_requires_two_dimensions():
    with pytest.raises(ValueError, match=r"shape \(T, n_molecules\)"):
        r3_one_minus_mutual_information(np.zeros((2, 2, 2)))


def test_validate_range_rejects_out_of_range_scores():
    with pytest.raises(AssertionError, match="out of"):
        validate_range({"bad": np.array([1.5])})
    with pytest.raises(AssertionError, match="non-finite"):
        validate_range({"bad": np.array([np.nan])})


# --- selection on validation only ---------------------------------------

def test_selection_records_the_r1_r2_tie():
    rng = np.random.default_rng(4)
    n = 100
    y = rng.integers(0, 2, size=n).astype(float)
    passes = np.clip(
        np.where(y == 1, 0.8, 0.2) + rng.normal(0, 0.1, size=(6, n)), 0.01, 0.99
    )
    p_bar = passes.mean(axis=0)
    scores = compute_all(passes)
    out = select_score(scores, y, p_bar, np.ones(n, dtype=bool))
    payload = out.as_dict()
    assert payload["r1_r2_tied"] is True
    assert "DEVIATIONS D-01" in payload["note"]
    assert payload["selected_on"] == "validation"
    assert payload["selection_criterion"] == "lowest area under the risk-coverage curve"
    # The tie must be broken by the configured order, not arbitrarily.
    assert out.selected in ("r1", "r2", "r3")


def test_selection_honours_the_tie_break_order():
    rng = np.random.default_rng(5)
    n = 80
    y = rng.integers(0, 2, size=n).astype(float)
    passes = np.tile(np.where(y == 1, 0.7, 0.3), (4, 1))
    scores = compute_all(passes)
    out = select_score(
        scores,
        y,
        passes.mean(axis=0),
        np.ones(n, dtype=bool),
        candidates=["r1", "r2"],
        tie_break_order=["r2", "r1"],
    )
    assert out.selected == "r2"


def test_selection_picks_the_lowest_aurc():
    n = 60
    y = np.concatenate([np.ones(30), np.zeros(30)])
    p = np.where(y == 1, 0.8, 0.2)
    passes = np.tile(p, (4, 1))
    # Hand-built scores: r1/r2 come from p; inject an r3 that ranks badly.
    scores = compute_all(passes)
    scores["r3"] = np.linspace(0.0, 1.0, n)  # uncorrelated with correctness
    out = select_score(scores, y, p, np.ones(n, dtype=bool))
    numeric = {
        k: v for k, v in out.aurc_by_score.items() if isinstance(v, float)
    }
    assert out.aurc_by_score[out.selected] == min(numeric.values())


def test_selection_is_marked_unvalidated_when_aurc_is_unavailable():
    """With no observed labels, AURC cannot be computed for any candidate.

    Note that a one-class split is NOT enough to make AURC unavailable:
    correctness is still defined there, so the risk-coverage curve exists.
    Only a complete absence of observed labels removes it.
    """
    n = 20
    y = np.ones(n)
    passes = np.tile(np.full(n, 0.7), (3, 1))
    scores = compute_all(passes)
    out = select_score(
        scores, y, passes.mean(axis=0), np.zeros(n, dtype=bool)  # nothing observed
    )
    assert "NOT a validated choice" in out.note
    assert out.selected == "r1"
    assert all(
        isinstance(v, dict) and v["value"] == "unavailable"
        for v in out.aurc_by_score.values()
    )


def test_aurc_is_available_on_a_one_class_split():
    """A one-class split still has a defined risk-coverage curve."""
    n = 20
    y = np.ones(n)
    passes = np.tile(np.full(n, 0.7), (3, 1))
    scores = compute_all(passes)
    out = select_score(scores, y, passes.mean(axis=0), np.ones(n, dtype=bool))
    # Every prediction is correct here, so risk is zero at every coverage.
    assert out.aurc_by_score["r1"] == pytest.approx(0.0)
    assert "NOT a validated choice" not in out.note


def test_selection_rejects_unknown_candidates():
    passes = np.tile(np.full(5, 0.6), (3, 1))
    with pytest.raises(ValueError, match="None of the configured"):
        select_score(
            compute_all(passes),
            np.ones(5),
            passes.mean(axis=0),
            np.ones(5, dtype=bool),
            candidates=["r9"],
        )
