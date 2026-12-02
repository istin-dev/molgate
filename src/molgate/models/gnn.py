"""GNN predictor with GCN, GIN and GAT backbones.

All three share the featurization (features/graphs.py), the readout, and the
training budget, so a comparison between them is a comparison of architectures.
They differ in whether the convolution consumes edge features: GIN (via GINEConv)
and GAT (via edge_dim) do; GCN does not, because GCNConv has no edge-feature
path. This is recorded per run as `uses_edge_features` (DEVIATIONS D-11).

Training uses masked binary cross-entropy (hard rule 3) with an optional
pos_weight computed from the TRAIN class balance only (hard rule 2), and early
stopping on validation ROC-AUC. The test split is never seen here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)

from ..config import Config
from ..eval.metrics import roc_auc
from ..features.graphs import EDGE_FEATURE_DIM, NODE_FEATURE_DIM

BACKBONES = ("gcn", "gin", "gat")
USES_EDGE_FEATURES = {"gcn": False, "gin": True, "gat": True}

_POOLS = {
    "mean": global_mean_pool,
    "sum": global_add_pool,
    "max": global_max_pool,
}


def set_seed(seed: int) -> None:
    """Fix every seed we can reach, for reproducible runs."""
    import random

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - CPU is enough for Tox21
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():  # pragma: no cover
        return torch.device("cuda")
    return torch.device("cpu")


class MolGNN(nn.Module):
    """Message-passing network producing one logit per task."""

    def __init__(
        self,
        *,
        backbone: str = "gin",
        node_dim: int = NODE_FEATURE_DIM,
        edge_dim: int = EDGE_FEATURE_DIM,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.3,
        readout: str = "mean",
        n_tasks: int = 1,
        gat_heads: int = 4,
    ) -> None:
        super().__init__()
        backbone = backbone.lower()
        if backbone not in BACKBONES:
            raise ValueError(f"gnn.backbone must be one of {BACKBONES}, got {backbone!r}.")
        if readout not in _POOLS:
            raise ValueError(
                f"gnn.readout must be one of {tuple(_POOLS)}, got {readout!r}."
            )
        if num_layers < 1:
            raise ValueError(f"gnn.num_layers must be >= 1, got {num_layers}.")

        self.backbone = backbone
        self.readout = readout
        self.dropout_p = float(dropout)
        self.n_tasks = int(n_tasks)
        self.uses_edge_features = USES_EDGE_FEATURES[backbone]

        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = (
            nn.Linear(edge_dim, hidden_dim) if self.uses_edge_features else None
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(self._make_conv(hidden_dim, gat_heads))
            # BatchNorm stays in eval mode during MC dropout (see mc_dropout.py).
            self.norms.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = nn.Dropout(self.dropout_p)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(hidden_dim, self.n_tasks),
        )

    def _make_conv(self, hidden_dim: int, gat_heads: int) -> nn.Module:
        if self.backbone == "gcn":
            return GCNConv(hidden_dim, hidden_dim)
        if self.backbone == "gin":
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            return GINEConv(mlp, edge_dim=hidden_dim)
        return GATConv(
            hidden_dim,
            hidden_dim // gat_heads if hidden_dim % gat_heads == 0 else hidden_dim,
            heads=gat_heads,
            concat=hidden_dim % gat_heads == 0,
            edge_dim=hidden_dim,
        )

    def forward(self, batch: Any) -> torch.Tensor:
        x = self.node_encoder(batch.x)
        edge_index = batch.edge_index
        edge_attr = None
        if self.edge_encoder is not None:
            attr = getattr(batch, "edge_attr", None)
            if attr is None or attr.numel() == 0:
                attr = torch.zeros(
                    (edge_index.size(1), EDGE_FEATURE_DIM),
                    dtype=x.dtype,
                    device=x.device,
                )
            edge_attr = self.edge_encoder(attr)

        for conv, norm in zip(self.convs, self.norms):
            if self.backbone == "gcn":
                h = conv(x, edge_index)
            else:
                h = conv(x, edge_index, edge_attr)
            h = norm(h)
            h = F.relu(h)
            h = self.dropout(h)
            x = x + h  # residual: keeps deep-ish stacks trainable on small data

        pooled = _POOLS[self.readout](x, batch.batch)
        return self.head(pooled)

    def config_summary(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "readout": self.readout,
            "dropout": self.dropout_p,
            "n_tasks": self.n_tasks,
            "num_layers": len(self.convs),
            "uses_edge_features": self.uses_edge_features,
            "n_parameters": int(sum(p.numel() for p in self.parameters())),
        }


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binary cross-entropy over OBSERVED labels only (hard rule 3).

    Missing entries contribute exactly zero to the loss and to the denominator.
    Returns 0.0 (with grad) when nothing is observed, so a batch of unlabelled
    molecules cannot produce NaN.
    """
    if logits.shape != targets.shape:
        raise ValueError(
            f"logits {tuple(logits.shape)} and targets {tuple(targets.shape)} "
            f"must have the same shape."
        )
    if mask.shape != targets.shape:
        raise ValueError(
            f"mask {tuple(mask.shape)} must match targets {tuple(targets.shape)}."
        )
    mask_f = mask.to(dtype=logits.dtype)
    per_element = F.binary_cross_entropy_with_logits(
        logits, targets.to(dtype=logits.dtype), reduction="none", pos_weight=pos_weight
    )
    total = (per_element * mask_f).sum()
    denom = mask_f.sum()
    if denom.item() == 0:
        return logits.sum() * 0.0
    return total / denom


@dataclass
class TrainingHistory:
    """What happened during training, for the run record."""

    epochs: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int = -1
    best_val_roc_auc: float | dict[str, str] | None = None
    stopped_early: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_epochs_run": len(self.epochs),
            "best_epoch": self.best_epoch,
            "best_val_roc_auc": self.best_val_roc_auc,
            "stopped_early": self.stopped_early,
            "selection_metric": "validation ROC-AUC (test never used)",
            "notes": self.notes,
            "epochs": self.epochs,
        }


@torch.no_grad()
def predict_logits(
    model: MolGNN,
    dataset: list[Data],
    *,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> np.ndarray:
    """Deterministic forward pass (model in eval mode). Shape (n, n_tasks)."""
    device = device or pick_device()
    model.to(device).eval()
    if not dataset:
        return np.zeros((0, model.n_tasks), dtype=float)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    out: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        out.append(model(batch).detach().cpu().numpy())
    return np.concatenate(out, axis=0)


def collect_targets(dataset: list[Data], n_tasks: int) -> tuple[np.ndarray, np.ndarray]:
    """Labels and observation mask for a dataset, in dataset order."""
    if not dataset:
        return (
            np.zeros((0, n_tasks), dtype=float),
            np.zeros((0, n_tasks), dtype=bool),
        )
    y = np.concatenate([d.y.numpy() for d in dataset], axis=0)
    m = np.concatenate([d.label_mask.numpy() for d in dataset], axis=0)
    return y.astype(float), m.astype(bool)


def train_gnn(
    train_dataset: list[Data],
    val_dataset: list[Data],
    cfg: Config,
    *,
    n_tasks: int = 1,
    pos_weight: float | None = None,
    seed: int | None = None,
    device: torch.device | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[MolGNN, TrainingHistory]:
    """Train with masked BCE and early stopping on validation ROC-AUC."""
    seed = int(cfg.get("run.seed") if seed is None else seed)
    set_seed(seed)
    device = device or pick_device()

    if not train_dataset:
        raise ValueError("Training dataset is empty; nothing to train on.")

    model = MolGNN(
        backbone=str(cfg.get("gnn.backbone", "gin")),
        hidden_dim=int(cfg.get("gnn.hidden_dim", 128)),
        num_layers=int(cfg.get("gnn.num_layers", 3)),
        dropout=float(cfg.get("gnn.dropout", 0.3)),
        readout=str(cfg.get("gnn.readout", "mean")),
        n_tasks=n_tasks,
        gat_heads=int(cfg.get("gnn.gat_heads", 4)),
    ).to(device)

    batch_size = int(cfg.get("gnn.batch_size", 64))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.get("gnn.lr", 1e-3)),
        weight_decay=float(cfg.get("gnn.weight_decay", 0.0)),
    )
    max_epochs = int(cfg.get("gnn.max_epochs", 100))
    patience = int(cfg.get("gnn.early_stopping_patience", 15))

    pw = (
        torch.tensor([float(pos_weight)] * n_tasks, device=device)
        if pos_weight
        else None
    )

    history = TrainingHistory()
    if not val_dataset:
        history.notes.append(
            "validation split is empty; early stopping disabled and the final "
            "epoch is kept. Model selection is therefore unvalidated."
        )

    # BatchNorm needs more than one graph per batch; drop a trailing batch of 1.
    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_dataset) % batch_size == 1 and len(train_dataset) > batch_size,
        generator=torch.Generator().manual_seed(seed),
    )

    best_score = -np.inf
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = masked_bce_loss(logits, batch.y, batch.label_mask, pw)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
            n_batches += 1

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(n_batches, 1),
        }

        if val_dataset:
            val_logits = predict_logits(
                model, val_dataset, batch_size=batch_size, device=device
            )
            val_probs = 1.0 / (1.0 + np.exp(-val_logits))
            y_val, m_val = collect_targets(val_dataset, n_tasks)
            score = roc_auc(y_val.ravel(), val_probs.ravel(), m_val.ravel())
            record["val_roc_auc"] = score
            numeric = score if isinstance(score, float) else None
            if numeric is None:
                record["val_roc_auc_note"] = "unavailable; early stopping cannot improve"
            elif numeric > best_score:
                best_score = numeric
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                history.best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        history.epochs.append(record)

        if val_dataset and epochs_without_improvement >= patience:
            history.stopped_early = True
            history.notes.append(
                f"early stopping at epoch {epoch}: no validation ROC-AUC "
                f"improvement for {patience} epochs"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        history.best_val_roc_auc = float(best_score)
    else:
        history.best_val_roc_auc = {
            "value": "unavailable",
            "reason": (
                "validation ROC-AUC was never computable (empty or one-class "
                "validation split); the final epoch was kept"
            ),
        }
        history.notes.append(
            "no checkpoint was selected by validation ROC-AUC; the final epoch "
            "is in use and model selection is unvalidated"
        )

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_config": model.config_summary(),
                "n_tasks": n_tasks,
                "seed": seed,
                # No data and no secrets in the checkpoint.
            },
            checkpoint_path,
        )

    return model, history


def load_checkpoint(path: Path, cfg: Config, n_tasks: int = 1) -> MolGNN:
    """Rebuild a model from a checkpoint written by `train_gnn`."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"No GNN checkpoint at {path}. Run `train-gnn` first."
        )
    blob = torch.load(path, map_location="cpu", weights_only=False)
    saved = blob.get("model_config", {})
    model = MolGNN(
        backbone=str(saved.get("backbone", cfg.get("gnn.backbone", "gin"))),
        hidden_dim=int(cfg.get("gnn.hidden_dim", 128)),
        num_layers=int(saved.get("num_layers", cfg.get("gnn.num_layers", 3))),
        dropout=float(saved.get("dropout", cfg.get("gnn.dropout", 0.3))),
        readout=str(saved.get("readout", cfg.get("gnn.readout", "mean"))),
        n_tasks=int(blob.get("n_tasks", n_tasks)),
        gat_heads=int(cfg.get("gnn.gat_heads", 4)),
    )
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model
