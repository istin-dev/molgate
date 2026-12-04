"""Masked metrics.

Every function here takes an explicit `mask` marking OBSERVED labels and
ignores everything else (hard rule 3). A metric that cannot be computed is
returned as an `unavailable` dict with a reason -- never as 0.0, never omitted
(PROJECT_RULES.md run records).

Counts of excluded (missing) entries are returned alongside every metric so
nothing is dropped silently.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..runrecord import unavailable

Metric = float | dict[str, str]

# np.trapz was renamed np.trapezoid in NumPy 2.0; support both.
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _as_arrays(
    y_true: Any, y_prob: Any, mask: Any | None
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Apply the mask and report how many entries it excluded."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"y_true and y_prob must have the same shape, got "
            f"{y_true.shape} and {y_prob.shape}."
        )
    n_total = int(y_true.size)
    if mask is None:
        # Treat NaN labels as missing so a caller cannot accidentally score them.
        keep = ~np.isnan(y_true)
    else:
        keep = np.asarray(mask, dtype=bool).ravel()
        if keep.shape != y_true.shape:
            raise ValueError(
                f"mask shape {keep.shape} does not match labels {y_true.shape}."
            )
        keep = keep & ~np.isnan(y_true)
    return y_true[keep], y_prob[keep], n_total, n_total - int(keep.sum())


def roc_auc(y_true: Any, y_prob: Any, mask: Any | None = None) -> Metric:
    yt, yp, _, _ = _as_arrays(y_true, y_prob, mask)
    if yt.size == 0:
        return unavailable("no observed labels in this split")
    classes = np.unique(yt)
    if classes.size < 2:
        return unavailable(
            f"one-class split: all {yt.size} observed labels are "
            f"{int(classes[0])}; ROC-AUC is undefined"
        )
    return float(roc_auc_score(yt, yp))


def pr_auc(y_true: Any, y_prob: Any, mask: Any | None = None) -> Metric:
    yt, yp, _, _ = _as_arrays(y_true, y_prob, mask)
    if yt.size == 0:
        return unavailable("no observed labels in this split")
    classes = np.unique(yt)
    if classes.size < 2:
        return unavailable(
            f"one-class split: all {yt.size} observed labels are "
            f"{int(classes[0])}; PR-AUC is undefined"
        )
    return float(average_precision_score(yt, yp))


def brier(y_true: Any, y_prob: Any, mask: Any | None = None) -> Metric:
    yt, yp, _, _ = _as_arrays(y_true, y_prob, mask)
    if yt.size == 0:
        return unavailable("no observed labels in this split")
    return float(np.mean((yp - yt) ** 2))


def accuracy(y_true: Any, y_prob: Any, mask: Any | None = None, threshold: float = 0.5) -> Metric:
    yt, yp, _, _ = _as_arrays(y_true, y_prob, mask)
    if yt.size == 0:
        return unavailable("no observed labels in this split")
    return float(np.mean((yp >= threshold).astype(float) == yt))


def expected_calibration_error(
    y_true: Any,
    y_prob: Any,
    mask: Any | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Top-label (confidence) ECE with `n_bins` equal-width bins (DEVIATIONS D-06).

    Confidence is max(p, 1-p) in [0.5, 1.0]; the predicted class is
    1[p >= 0.5]. Bins are equal-width over [0.5, 1.0]. Empty bins are skipped
    and the number of populated bins is reported.
    """
    yt, yp, _, n_excluded = _as_arrays(y_true, y_prob, mask)
    if yt.size == 0:
        return {
            "value": "unavailable",
            "reason": "no observed labels in this split",
            "n_bins": n_bins,
            "n_excluded_missing": n_excluded,
        }
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    confidence = np.maximum(yp, 1.0 - yp)
    predicted = (yp >= 0.5).astype(float)
    correct = (predicted == yt).astype(float)

    edges = np.linspace(0.5, 1.0, n_bins + 1)
    # Right-closed bins so confidence == 1.0 lands in the last bin.
    idx = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)

    total = yt.size
    ece = 0.0
    bins: list[dict[str, float]] = []
    for b in range(n_bins):
        sel = idx == b
        n_b = int(sel.sum())
        if n_b == 0:
            continue
        acc_b = float(correct[sel].mean())
        conf_b = float(confidence[sel].mean())
        ece += (n_b / total) * abs(acc_b - conf_b)
        bins.append(
            {
                "bin_lower": float(edges[b]),
                "bin_upper": float(edges[b + 1]),
                "n": n_b,
                "accuracy": acc_b,
                "mean_confidence": conf_b,
            }
        )

    return {
        "value": float(ece),
        "n_bins": n_bins,
        "n_populated_bins": len(bins),
        "n_scored": total,
        "n_excluded_missing": n_excluded,
        "bins": bins,
    }


def reliability_diagram(
    y_true: Any, y_prob: Any, mask: Any | None = None, n_bins: int = 15
) -> dict[str, Any]:
    """Data for a reliability diagram. Same binning as `expected_calibration_error`."""
    ece = expected_calibration_error(y_true, y_prob, mask, n_bins=n_bins)
    if ece.get("value") == "unavailable":
        return ece
    return {
        "n_bins": n_bins,
        "points": [
            {
                "mean_confidence": b["mean_confidence"],
                "accuracy": b["accuracy"],
                "n": b["n"],
            }
            for b in ece["bins"]
        ],
        "ece": ece["value"],
        "n_scored": ece["n_scored"],
        "n_excluded_missing": ece["n_excluded_missing"],
    }


def risk_coverage_curve(
    y_true: Any,
    y_prob: Any,
    reliability: Any,
    mask: Any | None = None,
    n_points: int = 50,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Risk-coverage curve, ranking molecules by descending reliability.

    At each coverage level c, the most reliable ceil(c*n) molecules are
    retained and risk is the error rate among them. Only observed labels take
    part; the number excluded is reported.
    """
    yt, yp, _, n_excluded = _as_arrays(y_true, y_prob, mask)
    rel = np.asarray(reliability, dtype=float).ravel()
    full_true = np.asarray(y_true, dtype=float).ravel()
    if rel.size != full_true.size:
        raise ValueError(
            f"reliability has {rel.size} entries but labels have {full_true.size}."
        )
    # Re-apply the same mask to reliability.
    if mask is None:
        keep = ~np.isnan(full_true)
    else:
        keep = np.asarray(mask, dtype=bool).ravel() & ~np.isnan(full_true)
    rel = rel[keep]

    n = yt.size
    if n == 0:
        return {
            "value": "unavailable",
            "reason": "no observed labels in this split",
            "n_excluded_missing": n_excluded,
        }

    errors = ((yp >= threshold).astype(float) != yt).astype(float)
    # Descending reliability; ties broken by index for determinism.
    order = np.lexsort((np.arange(n), -rel))
    errors_sorted = errors[order]
    cumulative = np.cumsum(errors_sorted)

    n_points = max(1, min(int(n_points), n))
    ks = np.unique(np.linspace(1, n, n_points).round().astype(int))
    points = [
        {
            "coverage": float(k / n),
            "risk": float(cumulative[k - 1] / k),
            "n_retained": int(k),
        }
        for k in ks
    ]
    return {
        "points": points,
        "aurc": _aurc_from_points(points),
        "n_scored": int(n),
        "n_excluded_missing": n_excluded,
    }


def _aurc_from_points(points: list[dict[str, float]]) -> float:
    """Trapezoidal area under the risk-coverage curve over coverage in [0,1]."""
    if len(points) < 2:
        return float(points[0]["risk"]) if points else float("nan")
    cov = np.asarray([p["coverage"] for p in points], dtype=float)
    risk = np.asarray([p["risk"] for p in points], dtype=float)
    if cov[-1] <= cov[0]:
        return float(risk.mean())
    return float(_trapz(risk, cov) / (cov[-1] - cov[0]))


def aurc(
    y_true: Any,
    y_prob: Any,
    reliability: Any,
    mask: Any | None = None,
    threshold: float = 0.5,
) -> Metric:
    """Area under the risk-coverage curve. Lower is better.

    Computed over every coverage level (one point per molecule) so that the
    value does not depend on a plotting resolution. This is the quantity used
    to choose the reliability score on validation (hard rule 2).
    """
    curve = risk_coverage_curve(
        y_true, y_prob, reliability, mask, n_points=10**9, threshold=threshold
    )
    if curve.get("value") == "unavailable":
        return unavailable(str(curve.get("reason", "risk-coverage unavailable")))
    return float(curve["aurc"])


def predictive_metrics(
    y_true: Any,
    y_prob: Any,
    mask: Any | None = None,
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """The standard bundle, with explicit counts of what was excluded."""
    yt, _, n_total, n_excluded = _as_arrays(y_true, y_prob, mask)
    return {
        "n_total": n_total,
        "n_scored": int(yt.size),
        "n_excluded_missing": int(n_excluded),
        "n_positive": int((yt == 1).sum()),
        "n_negative": int((yt == 0).sum()),
        "roc_auc": roc_auc(y_true, y_prob, mask),
        "pr_auc": pr_auc(y_true, y_prob, mask),
        "brier": brier(y_true, y_prob, mask),
        "accuracy": accuracy(y_true, y_prob, mask),
        "ece": expected_calibration_error(y_true, y_prob, mask, n_bins=n_bins),
    }
