"""Standardization, loading, duplicate grouping and masking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from molgate.data.loading import (
    class_balance,
    label_matrix,
    pos_weights,
    prepare_dataset,
)
from molgate.data.standardize import (
    StandardizationFailure,
    StandardizedMolecule,
    standardize_many,
    standardize_smiles,
)


# --- invalid SMILES are counted and reported, never dropped silently -----

@pytest.mark.parametrize(
    "bad,stage",
    [
        ("notasmiles", "parse"),
        ("C1CC", "parse"),
        ("", "parse"),
        (None, "parse"),
        ("C(C)(C)(C)(C)C", "sanitize"),
    ],
)
def test_invalid_smiles_return_failure_with_reason(bad, stage):
    out = standardize_smiles(bad)
    assert isinstance(out, StandardizationFailure)
    assert out.stage == stage
    assert out.reason, "every failure must carry a human-readable reason"


def test_standardization_report_counts_every_input():
    smiles = ["CCO", "notasmiles", "c1ccccc1", "C1CC", ""]
    good, report = standardize_many(smiles)
    assert report.n_input == 5
    assert report.n_valid == 2
    assert report.n_invalid == 3
    assert report.n_valid + report.n_invalid == report.n_input
    assert len(good) == 2
    # Reasons are grouped and countable.
    assert sum(report.reason_counts().values()) == 3


def test_largest_fragment_is_kept():
    out = standardize_smiles("CCO.Cl")
    assert isinstance(out, StandardizedMolecule)
    assert out.n_fragments_removed == 1
    plain = standardize_smiles("CCO")
    assert isinstance(plain, StandardizedMolecule)
    assert out.inchikey == plain.inchikey


def test_canonical_smiles_and_inchikey_are_deterministic():
    a = standardize_smiles("c1ccccc1")
    b = standardize_smiles("C1=CC=CC=C1")
    assert isinstance(a, StandardizedMolecule) and isinstance(b, StandardizedMolecule)
    assert a.canonical_smiles == b.canonical_smiles
    assert a.inchikey == b.inchikey


# --- duplicate grouping by InChIKey, before splitting ---------------------

def test_duplicates_grouped_by_inchikey(fixture_config):
    dataset = prepare_dataset(fixture_config)
    report = dataset.duplicate_report

    assert report["group_key"] == "inchikey"
    assert report["n_unique_groups"] == len(dataset.frame)
    assert report["n_records_collapsed"] > 0, (
        "the fixture contains CCO twice plus a CCO salt; they must collapse"
    )
    assert dataset.frame["inchikey"].is_unique

    # The ethanol group must have absorbed all three source records.
    ethanol = dataset.frame.loc[dataset.frame["smiles"] == "CCO"]
    assert len(ethanol) == 1
    assert int(ethanol["n_records"].iloc[0]) == 3
    assert "FIX0001" in ethanol["mol_ids"].iloc[0]
    assert "FIX0035" in ethanol["mol_ids"].iloc[0]
    assert "FIX0036" in ethanol["mol_ids"].iloc[0]


def test_invalid_rows_are_excluded_but_counted(fixture_config):
    dataset = prepare_dataset(fixture_config)
    summary = dataset.summary()
    assert summary["standardization"]["n_invalid"] == 4
    assert summary["standardization"]["n_input"] == (
        summary["standardization"]["n_valid"] + 4
    )
    assert summary["standardization"]["invalid_reasons"], "reasons must be reported"


def test_conflicting_duplicate_labels_become_missing_on_a_tie():
    from molgate.data.loading import _resolve_group_labels

    tie = pd.Series([0.0, 1.0])
    value, conflict = _resolve_group_labels(tie, "majority")
    assert conflict is True
    assert np.isnan(value), "a tie must become missing, never a guessed class"

    majority = pd.Series([1.0, 1.0, 0.0])
    value, conflict = _resolve_group_labels(majority, "majority")
    assert conflict is True
    assert value == 1.0

    dropped, conflict = _resolve_group_labels(pd.Series([0.0, 1.0]), "drop")
    assert conflict is True
    assert np.isnan(dropped)


# --- masking: missing is never negative ----------------------------------

def test_label_matrix_masks_missing(tiny_frame):
    labels, mask = label_matrix(tiny_frame, ["NR-AhR"])
    assert labels.shape == (8, 1)
    assert mask.shape == (8, 1)
    # Two entries are NaN in the fixture frame.
    assert int(mask.sum()) == 6
    # Missing entries are placeholders, excluded by the mask.
    assert mask[3, 0] == False  # noqa: E712
    assert mask[6, 0] == False  # noqa: E712
    # No NaN leaks into the label array.
    assert not np.isnan(labels).any()


def test_class_balance_counts_missing_separately(tiny_frame):
    balance = class_balance(tiny_frame, ["NR-AhR"])["NR-AhR"]
    assert balance["n_total"] == 8
    assert balance["n_observed"] == 6
    assert balance["n_missing"] == 2
    assert balance["n_positive"] == 3
    assert balance["n_negative"] == 3
    # Missing rows are not counted as negatives.
    assert balance["n_negative"] != balance["n_missing"] + 3


def test_pos_weight_from_counts(tiny_frame):
    weights = pos_weights(tiny_frame, ["NR-AhR"])
    assert weights["NR-AhR"] == pytest.approx(1.0)  # 3 negatives / 3 positives

    one_class = tiny_frame.copy()
    one_class["NR-AhR"] = [1.0] * 8
    assert pos_weights(one_class, ["NR-AhR"])["NR-AhR"] is None

    assert pos_weights(tiny_frame, ["NR-AhR"], enabled=False)["NR-AhR"] is None


def test_missing_raw_csv_gives_a_useful_error(fixture_config):
    fixture_config.set("data.raw_csv", "data/raw/does_not_exist.csv")
    with pytest.raises(FileNotFoundError, match="Put the MoleculeNet Tox21 CSV"):
        prepare_dataset(fixture_config)
