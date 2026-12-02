"""Percentile bootstrap intervals over test molecules.

Reproducible by construction: every interval is drawn from a
`numpy.random.default_rng(seed)` created inside the call, so the same seed and
the same inputs always give the same interval (tested).

Resamples that make a metric undefined -- a resample with only one class, say
-- are counted and excluded rather than silently dropped to zero.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

MetricFn = Callable[[np.ndarray, np.ndarray, np.ndarray], Any]


def bootstrap_metric(
    metric_fn: MetricFn,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """Percentile bootstrap CI for one metric, resampling MOLECULES.

    `metric_fn(y_true, y_prob, mask)` must return a float or an
    `unavailable` dict; the latter is counted as an undefined resample.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"y_true {y_true.shape} and y_prob {y_prob.shape} must match."
        )
    m = (
        np.ones_like(y_true, dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool).ravel()
    )
    if m.shape != y_true.shape:
        raise ValueError(f"mask {m.shape} does not match labels {y_true.shape}.")
    if resamples < 1:
        raise ValueError(f"eval.bootstrap.resamples must be >= 1, got {resamples}.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}."
        )

    point = metric_fn(y_true, y_prob, m)
    n = int(y_true.size)
    if n == 0:
        return {
            "point_estimate": point,
            "ci": {"value": "unavailable", "reason": "no molecules to resample"},
            "resamples": resamples,
            "seed": seed,
        }

    rng = np.random.default_rng(seed)
    values: list[float] = []
    n_undefined = 0
    for _ in range(resamples):
        idx = rng.integers(0, n, size=n)
        v = metric_fn(y_true[idx], y_prob[idx], m[idx])
        if isinstance(v, (int, float)) and np.isfinite(v):
            values.append(float(v))
        else:
            n_undefined += 1

    if not values:
        return {
            "point_estimate": point,
            "ci": {
                "value": "unavailable",
                "reason": (
                    f"the metric was undefined in all {resamples} bootstrap "
                    f"resamples (the split is probably one-class)"
                ),
            },
            "resamples": resamples,
            "n_undefined_resamples": n_undefined,
            "seed": seed,
        }

    alpha = 1.0 - confidence_level
    lo = float(np.percentile(values, 100.0 * alpha / 2.0))
    hi = float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point_estimate": point,
        "ci": {
            "lower": lo,
            "upper": hi,
            "confidence_level": confidence_level,
            "method": "percentile bootstrap over test molecules",
        },
        "bootstrap_mean": float(np.mean(values)),
        "bootstrap_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "resamples": resamples,
        "n_usable_resamples": len(values),
        "n_undefined_resamples": n_undefined,
        "seed": seed,
    }


def bootstrap_bundle(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Bootstrap intervals for the standard predictive metrics."""
    from .metrics import brier, expected_calibration_error, pr_auc, roc_auc

    def _ece(yt: np.ndarray, yp: np.ndarray, mk: np.ndarray) -> Any:
        out = expected_calibration_error(yt, yp, mk, n_bins=n_bins)
        return out.get("value")

    metrics: dict[str, MetricFn] = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece": _ece,
    }
    return {
        name: bootstrap_metric(
            fn,
            y_true,
            y_prob,
            mask,
            resamples=resamples,
            confidence_level=confidence_level,
            seed=seed,
        )
        for name, fn in metrics.items()
    }


def aggregate_over_seeds(
    per_seed: dict[int, Any], *, metric_path: str = ""
) -> dict[str, Any]:
    """Mean and sd of one metric across seeds.

    DEVIATIONS D-02: these seeds vary MODEL INITIALISATION only. The scaffold
    split is identical across them, so this spread is initialisation variance
    and must not be described as split variance.
    """
    numeric: dict[int, float] = {}
    unavailable: dict[int, Any] = {}
    for seed, value in per_seed.items():
        if isinstance(value, (int, float)) and np.isfinite(value):
            numeric[int(seed)] = float(value)
        else:
            unavailable[int(seed)] = value

    if not numeric:
        return {
            "metric": metric_path,
            "value": "unavailable",
            "reason": "the metric was unavailable for every seed",
            "per_seed": {**unavailable},
            "seed_variation": "model_init_only",
        }
    values = list(numeric.values())
    return {
        "metric": metric_path,
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "n_seeds": len(values),
        "per_seed": numeric,
        "unavailable_seeds": unavailable or None,
        "seed_variation": "model_init_only",
        "note": (
            "spread across seeds is model-initialisation variance; the scaffold "
            "split is identical for every seed (DEVIATIONS D-02)"
        ),
    }
