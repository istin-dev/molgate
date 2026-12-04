"""Routing: FAST if r >= tau, otherwise EVIDENCE.

The GNN prediction, the calibrated probability and the reliability score are
stored UNCHANGED beside the route (hard rule 4). Nothing downstream --
retrieval, the evidence flag, or a generated summary -- is allowed to write
these columns. `assert_predictions_unchanged` exists so that callers and tests
can prove it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

FAST = "FAST"
EVIDENCE = "EVIDENCE"

#: Columns that hold model output. Immutable once written.
PREDICTION_COLUMNS = ("prediction", "calibrated_probability", "reliability")


@dataclass(frozen=True)
class RoutingDecision:
    route: str
    reason: str


def route_one(reliability: float, tau: float) -> RoutingDecision:
    """Route a single molecule. Deterministic for fixed inputs."""
    if reliability >= tau:
        return RoutingDecision(
            FAST, f"reliability {reliability:.4f} >= tau {tau:.4f}"
        )
    return RoutingDecision(
        EVIDENCE, f"reliability {reliability:.4f} < tau {tau:.4f}"
    )


def route_many(reliability: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised routing. Returns (routes, reasons), both length n."""
    rel = np.asarray(reliability, dtype=float).ravel()
    if not np.isfinite(tau):
        raise ValueError(f"tau must be finite, got {tau}.")
    is_fast = rel >= tau
    routes = np.where(is_fast, FAST, EVIDENCE)
    reasons = np.array(
        [
            f"reliability {r:.4f} {'>=' if f else '<'} tau {tau:.4f}"
            for r, f in zip(rel, is_fast)
        ],
        dtype=object,
    )
    return routes, reasons


def build_routing_table(
    *,
    inchikeys: list[str],
    smiles: list[str],
    predictions: np.ndarray,
    calibrated_probabilities: np.ndarray,
    reliability: np.ndarray,
    tau: float,
    reliability_score_name: str,
    threshold_mode: str,
    model_version: str,
    config_version: str,
    labels: np.ndarray | None = None,
    label_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """The routing.csv contents.

    Model output columns come first and are written exactly once, here.
    """
    n = len(inchikeys)
    for name, arr in (
        ("smiles", smiles),
        ("predictions", predictions),
        ("calibrated_probabilities", calibrated_probabilities),
        ("reliability", reliability),
    ):
        if len(arr) != n:
            raise ValueError(
                f"{name} has {len(arr)} entries but there are {n} molecules."
            )

    routes, reasons = route_many(reliability, tau)
    frame = pd.DataFrame(
        {
            "inchikey": inchikeys,
            "smiles": smiles,
            # --- model output, immutable ---
            "prediction": np.asarray(predictions, dtype=int),
            "calibrated_probability": np.asarray(calibrated_probabilities, dtype=float),
            "reliability": np.asarray(reliability, dtype=float),
            # --- gate ---
            "route": routes,
            "reason": reasons,
            "tau": float(tau),
            "reliability_score": reliability_score_name,
            "threshold_mode": threshold_mode,
            "model_version": model_version,
            "config_version": config_version,
        }
    )
    if labels is not None:
        frame["label"] = np.asarray(labels, dtype=float)
    if label_mask is not None:
        frame["label_observed"] = np.asarray(label_mask, dtype=bool)
    return frame


def prediction_fingerprint(frame: pd.DataFrame) -> str:
    """A stable hash of the model-output columns only.

    Used to prove that retrieval, flagging and generation did not touch the
    prediction (hard rule 4).
    """
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Frame is missing model-output column(s): {missing}.")
    key_cols = ["inchikey", *PREDICTION_COLUMNS] if "inchikey" in frame.columns else list(PREDICTION_COLUMNS)
    subset = frame[key_cols]
    if "inchikey" in subset.columns:
        subset = subset.sort_values("inchikey")
    payload = subset.to_csv(index=False, float_format="%.12g").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_predictions_unchanged(
    before: pd.DataFrame, after: pd.DataFrame, context: str = ""
) -> None:
    """Raise if any model-output column changed. Hard rule 4's enforcement point."""
    fp_before = prediction_fingerprint(before)
    fp_after = prediction_fingerprint(after)
    if fp_before != fp_after:
        where = f" after {context}" if context else ""
        raise AssertionError(
            f"The stored prediction changed{where}. Retrieved evidence and "
            f"generated text must never modify prediction, "
            f"calibrated_probability or reliability (PROJECT_RULES.md hard rule 4).\n"
            f"  before: {fp_before}\n  after:  {fp_after}"
        )


def routing_summary(frame: pd.DataFrame) -> dict[str, Any]:
    n = int(len(frame))
    n_evidence = int((frame["route"] == EVIDENCE).sum())
    return {
        "n_molecules": n,
        "n_fast": n - n_evidence,
        "n_evidence": n_evidence,
        "retrieval_rate": (n_evidence / n) if n else None,
        "tau": float(frame["tau"].iloc[0]) if n else None,
        "reliability_score": str(frame["reliability_score"].iloc[0]) if n else None,
        "threshold_mode": str(frame["threshold_mode"].iloc[0]) if n else None,
        "prediction_fingerprint": prediction_fingerprint(frame) if n else None,
    }
