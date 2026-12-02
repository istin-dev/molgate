"""Fingerprint baselines: Random Forest and XGBoost on Morgan/ECFP4.

Both use the same split and the same fingerprint spec as each other. Class
weights and any other fitted statistic come from TRAIN ONLY (hard rule 2).
Missing labels are excluded from fitting rather than read as negatives
(hard rule 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ..config import Config
from ..eval.metrics import predictive_metrics
from ..features.fingerprints import FingerprintSpec, matrix_from_smiles, spec_from_config
from ..runrecord import unavailable


@dataclass
class BaselineResult:
    """One fitted baseline, its validation metrics and its held-out predictions."""

    name: str
    endpoint: str
    fingerprint: dict[str, Any]
    n_train: int
    val_metrics: dict[str, Any]
    test_metrics: dict[str, Any] | dict[str, str]
    val_probabilities: np.ndarray
    test_probabilities: np.ndarray | None
    notes: list[str]


def _observed(frame: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    """Rows with an observed label for this endpoint. Missing is never 0."""
    return frame.loc[frame[endpoint].notna()].reset_index(drop=True)


def _fit_arrays(
    frame: pd.DataFrame, endpoint: str, spec: FingerprintSpec
) -> tuple[np.ndarray, np.ndarray]:
    obs = _observed(frame, endpoint)
    x = matrix_from_smiles(obs["smiles"].tolist(), spec)
    y = obs[endpoint].to_numpy(dtype=float)
    return x, y


def _probabilities(model: Any, x: np.ndarray) -> np.ndarray:
    """P(class 1), handling a model fitted on a single observed class."""
    if x.shape[0] == 0:
        return np.zeros((0,), dtype=float)
    proba = model.predict_proba(x)
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1.0 in classes or 1 in classes:
        col = classes.index(1.0) if 1.0 in classes else classes.index(1)
        return np.asarray(proba[:, col], dtype=float)
    # Model never saw a positive; P(1) is 0 under its own hypothesis.
    return np.zeros((x.shape[0],), dtype=float)


def train_random_forest(
    train: pd.DataFrame,
    endpoint: str,
    spec: FingerprintSpec,
    cfg: Config,
    seed: int,
) -> tuple[Any, list[str]]:
    notes: list[str] = []
    x, y = _fit_arrays(train, endpoint, spec)
    if x.shape[0] == 0:
        raise ValueError(
            f"No training molecules have an observed label for endpoint "
            f"{endpoint!r}. Check data.endpoint and the raw CSV."
        )
    if np.unique(y).size < 2:
        notes.append(
            f"train split is one-class for {endpoint} "
            f"(all labels are {int(np.unique(y)[0])}); RF cannot learn a boundary"
        )
    node = cfg.get("baselines.random_forest", {})
    model = RandomForestClassifier(
        n_estimators=int(node.get("n_estimators", 300)),
        max_depth=node.get("max_depth", None),
        min_samples_leaf=int(node.get("min_samples_leaf", 1)),
        class_weight=node.get("class_weight", "balanced"),
        n_jobs=int(node.get("n_jobs", -1)),
        random_state=int(seed),
    )
    model.fit(x, y)
    return model, notes


def train_xgboost(
    train: pd.DataFrame,
    endpoint: str,
    spec: FingerprintSpec,
    cfg: Config,
    seed: int,
    pos_weight: float | None,
) -> tuple[Any, list[str]]:
    notes: list[str] = []
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover - dependency documented in README
        raise ImportError(
            "xgboost is required for the XGBoost baseline. "
            "Install it with `pip install xgboost`."
        ) from exc

    x, y = _fit_arrays(train, endpoint, spec)
    if np.unique(y).size < 2:
        notes.append(
            f"train split is one-class for {endpoint}; XGBoost will predict a constant"
        )
    node = cfg.get("baselines.xgboost", {})
    model = XGBClassifier(
        n_estimators=int(node.get("n_estimators", 300)),
        max_depth=int(node.get("max_depth", 6)),
        learning_rate=float(node.get("learning_rate", 0.1)),
        subsample=float(node.get("subsample", 0.8)),
        colsample_bytree=float(node.get("colsample_bytree", 0.8)),
        reg_lambda=float(node.get("reg_lambda", 1.0)),
        n_jobs=int(node.get("n_jobs", -1)),
        random_state=int(seed),
        eval_metric="logloss",
        # pos_weight comes from TRAIN class balance only.
        scale_pos_weight=float(pos_weight) if pos_weight else 1.0,
        tree_method="hist",
    )
    model.fit(x, y)
    return model, notes


def evaluate_baseline(
    model: Any,
    frame: pd.DataFrame,
    endpoint: str,
    spec: FingerprintSpec,
    *,
    n_bins: int = 15,
) -> tuple[dict[str, Any], np.ndarray]:
    """Metrics on one split. Missing labels are excluded and counted."""
    obs = _observed(frame, endpoint)
    if obs.empty:
        return (
            {
                "n_total": int(len(frame)),
                "n_scored": 0,
                "n_excluded_missing": int(len(frame)),
                "roc_auc": unavailable("no observed labels in this split"),
                "pr_auc": unavailable("no observed labels in this split"),
            },
            np.zeros((0,), dtype=float),
        )
    x = matrix_from_smiles(obs["smiles"].tolist(), spec)
    probs = _probabilities(model, x)
    y = obs[endpoint].to_numpy(dtype=float)
    metrics = predictive_metrics(y, probs, mask=None, n_bins=n_bins)
    metrics["n_total"] = int(len(frame))
    metrics["n_excluded_missing"] = int(len(frame) - len(obs))
    return metrics, probs


def train_baselines(
    train: pd.DataFrame,
    val: pd.DataFrame,
    endpoint: str,
    cfg: Config,
    *,
    pos_weight: float | None,
    seed: int,
) -> dict[str, BaselineResult]:
    """Fit RF and XGBoost on train, score on validation.

    The test split is NOT touched here (hard rule 2). `evaluate` scores test.
    """
    spec = spec_from_config(cfg.get("fingerprints.baseline", {}))
    n_bins = int(cfg.get("eval.ece_bins", 15))
    results: dict[str, BaselineResult] = {}

    rf, rf_notes = train_random_forest(train, endpoint, spec, cfg, seed)
    rf_val, rf_probs = evaluate_baseline(rf, val, endpoint, spec, n_bins=n_bins)
    results["random_forest"] = BaselineResult(
        name="random_forest",
        endpoint=endpoint,
        fingerprint=spec.as_dict(),
        n_train=int(train[endpoint].notna().sum()),
        val_metrics=rf_val,
        test_metrics={"value": "not run", "reason": "test is scored only in evaluate"},
        val_probabilities=rf_probs,
        test_probabilities=None,
        notes=rf_notes,
    )

    xgb, xgb_notes = train_xgboost(train, endpoint, spec, cfg, seed, pos_weight)
    xgb_val, xgb_probs = evaluate_baseline(xgb, val, endpoint, spec, n_bins=n_bins)
    results["xgboost"] = BaselineResult(
        name="xgboost",
        endpoint=endpoint,
        fingerprint=spec.as_dict(),
        n_train=int(train[endpoint].notna().sum()),
        val_metrics=xgb_val,
        test_metrics={"value": "not run", "reason": "test is scored only in evaluate"},
        val_probabilities=xgb_probs,
        test_probabilities=None,
        notes=xgb_notes,
    )

    # Keep the fitted estimators available to the caller without putting them
    # in the serialisable result.
    results["random_forest"].model = rf  # type: ignore[attr-defined]
    results["xgboost"].model = xgb  # type: ignore[attr-defined]
    return results


def result_summary(results: dict[str, BaselineResult]) -> dict[str, Any]:
    return {
        name: {
            "endpoint": r.endpoint,
            "fingerprint": r.fingerprint,
            "n_train_observed": r.n_train,
            "validation": r.val_metrics,
            "test": r.test_metrics,
            "notes": r.notes,
        }
        for name, r in results.items()
    }
