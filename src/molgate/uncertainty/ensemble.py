"""Optional compact deep ensemble.

M members differ only in initialisation seed; the architecture, featurization
and training budget are identical. This is the alternative to MC dropout and
the choice is explicit in `uncertainty.method`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from torch_geometric.data import Data

from ..config import Config
from ..models.gnn import MolGNN, predict_logits, train_gnn


def train_ensemble(
    train_dataset: list[Data],
    val_dataset: list[Data],
    cfg: Config,
    *,
    n_tasks: int = 1,
    pos_weight: float | None = None,
    checkpoint_dir: Path | None = None,
) -> tuple[list[MolGNN], list[dict[str, Any]]]:
    """Train M members with different seeds. Validation is used for early
    stopping only; the test split is never touched."""
    members = int(cfg.get("uncertainty.ensemble.members", 5))
    if members < 1:
        raise ValueError(
            f"uncertainty.ensemble.members must be >= 1, got {members}."
        )
    base_seed = int(cfg.get("run.seed"))
    models: list[MolGNN] = []
    histories: list[dict[str, Any]] = []
    for m in range(members):
        seed = base_seed + 1000 * (m + 1)
        ckpt = (
            checkpoint_dir / f"ensemble_member_{m}.pt" if checkpoint_dir else None
        )
        model, history = train_gnn(
            train_dataset,
            val_dataset,
            cfg,
            n_tasks=n_tasks,
            pos_weight=pos_weight,
            seed=seed,
            checkpoint_path=ckpt,
        )
        models.append(model)
        record = history.as_dict()
        record["member"] = m
        record["seed"] = seed
        histories.append(record)
    return models, histories


def ensemble_logits(
    models: list[MolGNN],
    dataset: list[Data],
    *,
    batch_size: int = 64,
) -> np.ndarray:
    """Logits of shape (n_members, n_molecules, n_tasks)."""
    if not models:
        raise ValueError("No ensemble members were provided.")
    if not dataset:
        return np.zeros((len(models), 0, models[0].n_tasks), dtype=float)
    return np.stack(
        [predict_logits(m, dataset, batch_size=batch_size) for m in models], axis=0
    )
