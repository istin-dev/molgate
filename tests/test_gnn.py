"""Featurization shapes, masked loss, backbone selection."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from molgate.features.graphs import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    frame_to_dataset,
    mol_to_data,
)
from molgate.models.gnn import BACKBONES, MolGNN, masked_bce_loss, predict_logits


def test_mol_to_data_shapes():
    data = mol_to_data("c1ccccc1", np.array([1.0]), np.array([True]), inchikey="K-F-N")
    assert data.x.shape == (6, NODE_FEATURE_DIM)
    # Benzene has 6 bonds, stored as 12 directed edges.
    assert data.edge_index.shape == (2, 12)
    assert data.edge_attr.shape == (12, EDGE_FEATURE_DIM)
    assert data.y.shape == (1, 1)
    assert data.label_mask.shape == (1, 1)
    assert data.inchikey == "K-F-N"


def test_single_atom_molecule_has_valid_empty_edges():
    data = mol_to_data("O", np.array([0.0]), np.array([True]))
    assert data.x.shape == (1, NODE_FEATURE_DIM)
    assert data.edge_index.shape == (2, 0)
    assert data.edge_attr.shape == (0, EDGE_FEATURE_DIM)


def test_unknown_element_falls_into_the_other_slot():
    # Uranium is not in ATOM_TYPES, so the trailing OTHER slot must fire.
    data = mol_to_data("[U]", np.array([0.0]), np.array([True]))
    assert data.x.shape == (1, NODE_FEATURE_DIM)
    assert data.x.sum() > 0


def test_frame_to_dataset_counts_failures(tiny_frame):
    dataset, report = frame_to_dataset(tiny_frame, ["NR-AhR"])
    assert report["n_input"] == 8
    assert report["n_featurized"] == 8
    assert report["n_failed"] == 0
    assert report["node_feature_dim"] == NODE_FEATURE_DIM

    broken = tiny_frame.copy()
    broken.loc[0, "smiles"] = "notasmiles"
    dataset, report = frame_to_dataset(broken, ["NR-AhR"])
    assert report["n_failed"] == 1
    assert report["n_featurized"] == 7
    assert report["failures"][0]["reason"], "a failure must carry a reason"


@pytest.mark.parametrize("backbone", BACKBONES)
def test_every_backbone_produces_the_right_output_shape(backbone):
    model = MolGNN(backbone=backbone, hidden_dim=16, num_layers=2, gat_heads=2, n_tasks=1)
    dataset = [
        mol_to_data(s, np.array([1.0]), np.array([True]))
        for s in ("CCO", "c1ccccc1", "Cc1ccccc1", "O")
    ]
    logits = predict_logits(model, dataset, batch_size=4)
    assert logits.shape == (4, 1)
    assert np.isfinite(logits).all()


def test_multitask_output_shape():
    model = MolGNN(backbone="gin", hidden_dim=16, num_layers=2, n_tasks=3)
    dataset = [
        mol_to_data(s, np.zeros(3), np.ones(3, dtype=bool))
        for s in ("CCO", "c1ccccc1")
    ]
    assert predict_logits(model, dataset, batch_size=2).shape == (2, 3)


def test_backbone_edge_feature_usage_is_recorded():
    assert MolGNN(backbone="gcn", hidden_dim=8, num_layers=1).uses_edge_features is False
    assert MolGNN(backbone="gin", hidden_dim=8, num_layers=1).uses_edge_features is True
    assert MolGNN(backbone="gat", hidden_dim=8, num_layers=1, gat_heads=2).uses_edge_features is True
    summary = MolGNN(backbone="gin", hidden_dim=8, num_layers=1).config_summary()
    assert "uses_edge_features" in summary
    assert summary["n_parameters"] > 0


def test_invalid_model_settings_are_rejected():
    with pytest.raises(ValueError, match="gnn.backbone must be"):
        MolGNN(backbone="transformer")
    with pytest.raises(ValueError, match="gnn.readout must be"):
        MolGNN(readout="median")
    with pytest.raises(ValueError, match="num_layers must be >= 1"):
        MolGNN(num_layers=0)


# --- masked loss ---------------------------------------------------------

def test_masked_loss_ignores_missing_entries():
    logits = torch.tensor([[2.0], [-2.0]])
    targets = torch.tensor([[1.0], [1.0]])
    # The second molecule's label is missing, so only the first contributes.
    mask = torch.tensor([[True], [False]])

    masked = masked_bce_loss(logits, targets, mask)
    only_first = masked_bce_loss(
        logits[:1], targets[:1], torch.tensor([[True]])
    )
    assert torch.allclose(masked, only_first)


def test_masked_loss_differs_from_treating_missing_as_negative():
    logits = torch.tensor([[2.0], [2.0]])
    targets = torch.tensor([[1.0], [0.0]])  # second is actually MISSING
    masked = masked_bce_loss(logits, targets, torch.tensor([[True], [False]]))
    as_negative = masked_bce_loss(logits, targets, torch.tensor([[True], [True]]))
    assert not torch.allclose(masked, as_negative), (
        "treating a missing label as negative must change the loss; if it does "
        "not, masking is not working"
    )


def test_masked_loss_is_zero_when_nothing_is_observed():
    logits = torch.tensor([[1.5], [-0.5]], requires_grad=True)
    targets = torch.zeros(2, 1)
    mask = torch.zeros(2, 1, dtype=torch.bool)
    loss = masked_bce_loss(logits, targets, mask)
    assert float(loss.detach()) == 0.0
    loss.backward()  # must not produce NaN gradients
    assert torch.isfinite(logits.grad).all()


def test_masked_loss_applies_pos_weight():
    logits = torch.tensor([[0.0]])
    targets = torch.tensor([[1.0]])
    mask = torch.tensor([[True]])
    plain = masked_bce_loss(logits, targets, mask)
    weighted = masked_bce_loss(logits, targets, mask, pos_weight=torch.tensor([3.0]))
    assert float(weighted) > float(plain)


def test_masked_loss_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        masked_bce_loss(torch.zeros(2, 1), torch.zeros(3, 1), torch.ones(3, 1, dtype=torch.bool))
    with pytest.raises(ValueError, match="mask"):
        masked_bce_loss(torch.zeros(2, 1), torch.zeros(2, 1), torch.ones(3, 1, dtype=torch.bool))


def test_masked_loss_only_counts_observed_in_the_denominator():
    # Two identical observed examples plus two missing ones must give the same
    # mean loss as the two observed examples alone.
    logits = torch.tensor([[1.0], [1.0], [5.0], [-5.0]])
    targets = torch.tensor([[1.0], [1.0], [0.0], [1.0]])
    mask = torch.tensor([[True], [True], [False], [False]])
    assert torch.allclose(
        masked_bce_loss(logits, targets, mask),
        masked_bce_loss(logits[:2], targets[:2], mask[:2]),
    )
