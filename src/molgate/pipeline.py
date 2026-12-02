"""Shared pipeline helpers used by the CLI stages and the demo.

State that one stage fits and a later stage consumes is written under
`outputs/state/` (gitignored). Each artifact records WHICH SPLIT it was fitted
on, so a leakage check is a file read rather than a code audit (hard rule 2):

  gnn.pt            trained weights            fitted on: train (+ val for early stopping)
  calibration.json  temperature, r-score       fitted on: validation
  gate.json         tau and its mode           fitted on: validation
  retrieval.json    fingerprint choice         fitted on: validation

A stage that needs an artifact which does not exist fails with the command
that produces it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config, resolve_endpoints
from .data.loading import label_matrix, read_processed
from .data.split import attach_split, read_split, subset
from .runrecord import detect_data_source

STATE_DIRNAME = "state"


def state_dir(cfg: Config) -> Path:
    root = Path(cfg.get("run.output_root", "outputs/runs")).parent
    path = root / STATE_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_state(cfg: Config, name: str, payload: dict[str, Any]) -> Path:
    path = state_dir(cfg) / name
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def read_state(cfg: Config, name: str, produced_by: str) -> dict[str, Any]:
    path = state_dir(cfg) / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing pipeline state {path.name} (expected at {path}). "
            f"Run `python -m molgate.cli {produced_by}` first."
        )
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def checkpoint_path(cfg: Config) -> Path:
    return Path(cfg.get("gnn.checkpoint_dir", "outputs/checkpoints")) / "gnn.pt"


@dataclass
class SplitFrames:
    """The three splits plus the endpoint list. Test is handed out reluctantly."""

    all: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    endpoints: list[str]

    @property
    def endpoint(self) -> str:
        return self.endpoints[0]

    def summary(self) -> dict[str, Any]:
        return {
            "n_total": int(len(self.all)),
            "n_train": int(len(self.train)),
            "n_val": int(len(self.val)),
            "n_test": int(len(self.test)),
            "endpoints": list(self.endpoints),
        }


def load_splits(cfg: Config) -> SplitFrames:
    """Read the processed dataset and its split assignments."""
    frame = read_processed(cfg)
    assignments = read_split(cfg)
    merged = attach_split(frame, assignments)
    endpoints = resolve_endpoints(cfg)
    missing = [e for e in endpoints if e not in merged.columns]
    if missing:
        raise ValueError(
            f"Processed dataset has no column(s) {missing}. The dataset was "
            f"prepared for a different endpoint; re-run prepare-data."
        )
    return SplitFrames(
        all=merged,
        train=subset(merged, "train"),
        val=subset(merged, "val"),
        test=subset(merged, "test"),
        endpoints=endpoints,
    )


def build_graph_dataset(frame: pd.DataFrame, endpoints: list[str]) -> tuple[list, dict[str, Any]]:
    from .features.graphs import frame_to_dataset

    return frame_to_dataset(frame, endpoints)


def stochastic_probabilities(
    model: Any,
    dataset: list,
    cfg: Config,
    temperature: float,
    *,
    models: list[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Per-pass calibrated probabilities and their mean.

    Returns (passes, p_bar, info) where `passes` has shape (T, n) for the first
    task. The calibration temperature is applied to every pass, so the mean is
    a mean of calibrated probabilities (docs/paper.tex IV.B).
    """
    from .uncertainty.calibration import apply_temperature
    from .uncertainty.ensemble import ensemble_logits
    from .uncertainty.mc_dropout import mc_dropout_logits
    from .models.gnn import predict_logits

    method = str(cfg.get("uncertainty.method", "mc_dropout"))
    batch_size = int(cfg.get("gnn.batch_size", 64))

    if not dataset:
        return (
            np.zeros((1, 0), dtype=float),
            np.zeros((0,), dtype=float),
            {"method": method, "n_passes": 0},
        )

    if method == "ensemble":
        if not models:
            raise ValueError(
                "uncertainty.method is 'ensemble' but no ensemble members were "
                "provided. Run `train-gnn` with that method set."
            )
        logits = ensemble_logits(models, dataset, batch_size=batch_size)
        info = {"method": "ensemble", "n_passes": int(logits.shape[0])}
    elif method == "mc_dropout":
        passes = int(cfg.get("uncertainty.mc_dropout.passes", 30))
        logits = mc_dropout_logits(
            model,
            dataset,
            passes=passes,
            batch_size=batch_size,
            seed=int(cfg.get("run.seed")),
        )
        info = {"method": "mc_dropout", "n_passes": passes}
    elif method == "none":
        logits = predict_logits(model, dataset, batch_size=batch_size)[None, ...]
        info = {
            "method": "none",
            "n_passes": 1,
            "note": "deterministic single pass; r3 (mutual information) is unavailable",
        }
    else:
        raise ValueError(
            f"uncertainty.method must be 'mc_dropout', 'ensemble' or 'none', "
            f"got {method!r}."
        )

    probs = apply_temperature(logits, temperature)  # (T, n, tasks)
    first_task = probs[:, :, 0]
    return first_task, first_task.mean(axis=0), info


def targets_for(frame: pd.DataFrame, endpoints: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Labels and observation mask for the first endpoint."""
    labels, mask = label_matrix(frame, endpoints)
    return labels[:, 0], mask[:, 0]


def reliability_from_passes(
    passes: np.ndarray, score_name: str
) -> np.ndarray:
    """One named reliability score from per-pass probabilities."""
    from .uncertainty.reliability import compute_all

    scores = compute_all(passes)
    if score_name not in scores:
        available = sorted(scores)
        raise ValueError(
            f"Reliability score {score_name!r} is unavailable with the current "
            f"uncertainty settings (available: {available}). r3 needs more than "
            f"one stochastic pass."
        )
    return scores[score_name]


def model_version_string(cfg: Config) -> str:
    return (
        f"{cfg.get('gnn.backbone', 'gin')}"
        f"-L{cfg.get('gnn.num_layers', 3)}"
        f"-H{cfg.get('gnn.hidden_dim', 128)}"
        f"-{cfg.get('uncertainty.method', 'mc_dropout')}"
    )


def config_version_string(cfg: Config) -> str:
    source = cfg.source.name if cfg.source else "in-memory"
    return f"{source}:endpoint={cfg.get('data.endpoint')}:seed={cfg.get('run.seed')}"


def fixture_limitations(cfg: Config) -> list[str]:
    """Limitations that must be stated on every fixture run (hard rule 1)."""
    return [
        "FIXTURE, not Tox21 results: every number in this run came from the "
        "tiny synthetic fixture in tests/fixtures and describes nothing about "
        "real chemistry.",
        "All hyperparameters, s_min, m, q_hi, q_lo and top_k are untuned "
        "placeholders from configs/default.yaml.",
        "Latency per path is not measured on fixture runs (DEVIATIONS D-08).",
    ]


def real_run_limitations(cfg: Config) -> list[str]:
    return [
        "Retrieval cannot improve predictive accuracy: the prediction is "
        "immutable by design, so ROC-AUC and PR-AUC reflect the GNN alone.",
        "Seed aggregation varies model initialisation only; the scaffold split "
        "is identical across seeds (DEVIATIONS D-02).",
        "One endpoint under a scaffold split leaves few positives in test, so "
        "routing-metric intervals are wide and policy comparisons are "
        "descriptive rather than significance claims.",
        "The literature channel reflects only the local corpus supplied by the "
        "operator and inherits its coverage and bias.",
        "Tox21 labels are in vitro assay outcomes, not clinical or regulatory "
        "determinations.",
    ]


def limitations_for(cfg: Config) -> list[str]:
    if detect_data_source(cfg) == "fixture":
        return fixture_limitations(cfg)
    return real_run_limitations(cfg)
