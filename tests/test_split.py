"""Scaffold split: determinism, disjointness and coverage."""

from __future__ import annotations

import pandas as pd
import pytest

from molgate.data.loading import prepare_dataset
from molgate.data.split import (
    assert_disjoint,
    attach_split,
    murcko_scaffold,
    random_split,
    scaffold_split,
    subset,
)


@pytest.fixture
def prepared(fixture_config) -> pd.DataFrame:
    return prepare_dataset(fixture_config).frame


def test_scaffold_split_is_disjoint(prepared):
    result = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=42)
    idx = result.indices()
    train, val, test = set(idx["train"]), set(idx["val"]), set(idx["test"])
    assert train & val == set()
    assert train & test == set()
    assert val & test == set()
    assert train | val | test == set(prepared["inchikey"])


def test_scaffold_split_is_deterministic(prepared):
    a = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=7)
    b = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=7)
    pd.testing.assert_frame_equal(a.assignments, b.assignments)


def test_different_seeds_can_give_different_splits(prepared):
    a = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=1)
    b = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=99)
    # Not guaranteed to differ for every pair of seeds, but the assignment must
    # at least remain internally valid for both.
    assert_disjoint(a, set(prepared["inchikey"]))
    assert_disjoint(b, set(prepared["inchikey"]))


def test_a_scaffold_group_never_straddles_splits(prepared):
    result = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=3)
    per_scaffold = result.assignments.groupby("scaffold")["split"].nunique()
    assert (per_scaffold == 1).all(), (
        "every molecule sharing a Bemis-Murcko scaffold must land in one split"
    )


def test_murcko_scaffold_of_acyclic_is_empty():
    assert murcko_scaffold("CCO") == ""
    assert murcko_scaffold("c1ccccc1") != ""


def test_murcko_scaffold_rejects_unparseable_smiles():
    with pytest.raises(ValueError, match="Cannot compute a scaffold"):
        murcko_scaffold("notasmiles")


def test_random_split_is_deterministic_and_disjoint(prepared):
    a = random_split(prepared, fractions=[0.6, 0.2, 0.2], seed=5)
    b = random_split(prepared, fractions=[0.6, 0.2, 0.2], seed=5)
    pd.testing.assert_frame_equal(a.assignments, b.assignments)
    assert_disjoint(a, set(prepared["inchikey"]))


def test_assert_disjoint_detects_leakage(prepared):
    result = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=11)
    leaky = result.assignments.copy()
    first_train = leaky.loc[leaky["split"] == "train", "inchikey"].iloc[0]
    # Duplicate one training molecule into test.
    leaky = pd.concat(
        [leaky, pd.DataFrame([{"inchikey": first_train, "scaffold": "x", "split": "test"}])],
        ignore_index=True,
    )
    broken = type(result)(
        assignments=leaky,
        method=result.method,
        seed=result.seed,
        fractions=result.fractions,
    )
    with pytest.raises(AssertionError, match="Split leakage"):
        assert_disjoint(broken)


def test_attach_split_fails_loudly_on_a_stale_split_file(prepared):
    result = scaffold_split(prepared, fractions=[0.8, 0.1, 0.1], seed=13)
    stale = result.assignments.iloc[:-2]
    with pytest.raises(ValueError, match="no split assignment"):
        attach_split(prepared, stale)


def test_subset_requires_a_split_column(prepared):
    with pytest.raises(ValueError, match="no 'split' column"):
        subset(prepared, "train")
    with pytest.raises(ValueError, match="split must be one of"):
        subset(prepared.assign(split="train"), "validation")


def test_fractions_are_validated(prepared):
    with pytest.raises(ValueError, match="exactly 3 entries"):
        scaffold_split(prepared, fractions=[0.8, 0.2], seed=1)
    with pytest.raises(ValueError, match="positive number"):
        scaffold_split(prepared, fractions=[0.0, 0.0, 0.0], seed=1)
