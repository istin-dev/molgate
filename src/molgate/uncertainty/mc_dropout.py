"""Monte Carlo dropout.

Dropout layers are active at inference while normalization layers stay in
evaluation mode (docs/paper.tex IV.B). Keeping BatchNorm in eval matters: if it
were left in train mode the running statistics would be updated by inference
batches and the "deterministic" prediction would depend on batch composition.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ..models.gnn import MolGNN, pick_device

_NORM_LAYERS = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.GroupNorm,
)
_DROPOUT_LAYERS = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.AlphaDropout)


def enable_mc_dropout(model: nn.Module) -> dict[str, int]:
    """Put the model in eval mode, then re-enable dropout layers only.

    Returns counts so a caller (or a test) can assert the intended state.
    """
    model.eval()
    n_dropout = 0
    n_norm = 0
    for module in model.modules():
        if isinstance(module, _DROPOUT_LAYERS):
            module.train()
            n_dropout += 1
        elif isinstance(module, _NORM_LAYERS):
            module.eval()
            n_norm += 1
    return {"n_dropout_active": n_dropout, "n_norm_in_eval": n_norm}


def dropout_states(model: nn.Module) -> dict[str, list[bool]]:
    """Training flags per layer kind, for assertions in tests."""
    return {
        "dropout_training": [
            m.training for m in model.modules() if isinstance(m, _DROPOUT_LAYERS)
        ],
        "norm_training": [
            m.training for m in model.modules() if isinstance(m, _NORM_LAYERS)
        ],
    }


@torch.no_grad()
def mc_dropout_logits(
    model: MolGNN,
    dataset: list[Data],
    *,
    passes: int,
    batch_size: int = 64,
    seed: int = 0,
    device: torch.device | None = None,
) -> np.ndarray:
    """Stochastic logits of shape (passes, n_molecules, n_tasks).

    The dropout masks are seeded, so repeated calls with the same seed give the
    same result while different passes still differ from one another.
    """
    if passes < 1:
        raise ValueError(f"uncertainty.mc_dropout.passes must be >= 1, got {passes}.")
    device = device or pick_device()
    model.to(device)
    state = enable_mc_dropout(model)
    if state["n_dropout_active"] == 0:
        raise ValueError(
            "MC dropout was requested but the model has no dropout layers "
            "(gnn.dropout is probably 0). Set gnn.dropout > 0 or use "
            "uncertainty.method: ensemble."
        )

    if not dataset:
        return np.zeros((passes, 0, model.n_tasks), dtype=float)

    out = np.zeros((passes, len(dataset), model.n_tasks), dtype=float)
    for t in range(passes):
        torch.manual_seed(seed + t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        chunks: list[np.ndarray] = []
        for batch in loader:
            batch = batch.to(device)
            chunks.append(model(batch).detach().cpu().numpy())
        out[t] = np.concatenate(chunks, axis=0)

    model.eval()  # leave the model deterministic again
    return out
