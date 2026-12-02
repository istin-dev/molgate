"""Reliability scores r1, r2, r3 and their validation-only selection.

Definitions (docs/paper.tex IV.B), with p_bar the mean calibrated probability
over MC-dropout passes or ensemble members:

  r1 = max(p_bar, 1 - p_bar)                       calibrated max-probability
  r2 = 1 - H_b(p_bar) / log 2                      1 minus (normalised) binary entropy
  r3 = 1 - MI / log 2                              1 minus (normalised) mutual information
       where MI = H_b(p_bar) - mean_t H_b(p_t)

All three lie in [0, 1]. Higher means more reliable.

IMPORTANT (docs/DEVIATIONS.md D-01): for single-task binary classification r1
and r2 are both strictly monotone increasing in |p_bar - 0.5|, so they induce
the SAME ranking and therefore the same risk-coverage curve and the same AURC.
Selection between them is a tie, broken deterministically and reported as a tie
rather than presented as an empirical finding.

The score is selected by LOWEST validation AURC. The test split is never read
here (hard rule 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..eval.metrics import aurc

LOG2 = float(np.log(2.0))
SCORES = ("r1", "r2", "r3")
_EPS = 1e-12


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    """Binary entropy in nats, numerically safe at p in {0, 1}."""
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def r1_max_probability(p_bar: np.ndarray) -> np.ndarray:
    p = np.asarray(p_bar, dtype=float)
    return np.maximum(p, 1.0 - p)


def r2_one_minus_entropy(p_bar: np.ndarray) -> np.ndarray:
    return 1.0 - _binary_entropy(p_bar) / LOG2


def r3_one_minus_mutual_information(passes: np.ndarray) -> np.ndarray:
    """1 - MI/log2 from per-pass probabilities of shape (T, n).

    MI = H_b(mean_t p_t) - mean_t H_b(p_t) is the epistemic part of the
    uncertainty. It needs T > 1; with a single pass MI is identically zero and
    r3 would be a constant 1.0, which carries no information.
    """
    arr = np.asarray(passes, dtype=float)
    if arr.ndim != 2:
        raise ValueError(
            f"passes must have shape (T, n_molecules), got {arr.shape}."
        )
    if arr.shape[0] < 2:
        raise ValueError(
            "r3 (mutual information) needs more than one stochastic pass. "
            "Set uncertainty.mc_dropout.passes > 1 or use an ensemble."
        )
    p_bar = arr.mean(axis=0)
    total = _binary_entropy(p_bar)
    aleatoric = _binary_entropy(arr).mean(axis=0)
    mi = np.clip(total - aleatoric, 0.0, LOG2)
    return 1.0 - mi / LOG2


def compute_all(passes: np.ndarray) -> dict[str, np.ndarray]:
    """Every available reliability score from per-pass probabilities (T, n).

    r3 is omitted (rather than faked) when there is only one pass.
    """
    arr = np.asarray(passes, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    p_bar = arr.mean(axis=0)
    scores: dict[str, np.ndarray] = {
        "r1": r1_max_probability(p_bar),
        "r2": r2_one_minus_entropy(p_bar),
    }
    if arr.shape[0] > 1:
        scores["r3"] = r3_one_minus_mutual_information(arr)
    return scores


def validate_range(scores: dict[str, np.ndarray]) -> None:
    """Every score must lie in [0, 1]. Fails loudly rather than clipping."""
    for name, values in scores.items():
        v = np.asarray(values, dtype=float)
        if v.size == 0:
            continue
        if not np.all(np.isfinite(v)):
            raise AssertionError(f"reliability score {name} contains non-finite values.")
        lo, hi = float(v.min()), float(v.max())
        if lo < -1e-9 or hi > 1.0 + 1e-9:
            raise AssertionError(
                f"reliability score {name} out of [0, 1]: min={lo}, max={hi}."
            )


@dataclass(frozen=True)
class ReliabilitySelection:
    """Which score the gate will use, and the evidence for that choice."""

    selected: str
    aurc_by_score: dict[str, Any]
    selected_on: str
    tie_break_order: list[str]
    r1_r2_tied: bool
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "aurc_by_score": self.aurc_by_score,
            "selected_on": self.selected_on,
            "selection_criterion": "lowest area under the risk-coverage curve",
            "tie_break_order": list(self.tie_break_order),
            "r1_r2_tied": self.r1_r2_tied,
            "note": self.note,
        }


def select_score(
    scores: dict[str, np.ndarray],
    y_true: np.ndarray,
    p_bar: np.ndarray,
    mask: np.ndarray,
    *,
    candidates: list[str] | None = None,
    tie_break_order: list[str] | None = None,
    selected_on: str = "validation",
    tolerance: float = 1e-9,
) -> ReliabilitySelection:
    """Pick the reliability score with the lowest AURC on the given split.

    MUST be called with validation data only (hard rule 2).
    """
    candidates = [c for c in (candidates or list(SCORES)) if c in scores]
    tie_break_order = tie_break_order or list(SCORES)
    if not candidates:
        raise ValueError(
            f"None of the configured reliability candidates are available. "
            f"Available: {sorted(scores)}."
        )

    aurc_by_score: dict[str, Any] = {}
    numeric: dict[str, float] = {}
    for name in candidates:
        value = aurc(y_true, p_bar, scores[name], mask)
        aurc_by_score[name] = value
        if isinstance(value, float) and np.isfinite(value):
            numeric[name] = value

    notes: list[str] = []
    r1_r2_tied = False
    if "r1" in numeric and "r2" in numeric:
        r1_r2_tied = abs(numeric["r1"] - numeric["r2"]) <= tolerance
        if r1_r2_tied:
            notes.append(
                "r1 and r2 produced identical AURC, as expected for single-task "
                "binary classification (DEVIATIONS D-01); the tie was broken by "
                "tie_break_order, not by evidence"
            )

    if not numeric:
        fallback = next(
            (name for name in tie_break_order if name in candidates), candidates[0]
        )
        notes.append(
            "AURC was unavailable for every candidate (the split has no observed "
            "labels or is one-class); the score was taken from tie_break_order "
            "and is NOT a validated choice"
        )
        return ReliabilitySelection(
            selected=fallback,
            aurc_by_score=aurc_by_score,
            selected_on=selected_on,
            tie_break_order=tie_break_order,
            r1_r2_tied=r1_r2_tied,
            note="; ".join(notes),
        )

    best_value = min(numeric.values())
    tied = [n for n, v in numeric.items() if abs(v - best_value) <= tolerance]
    if len(tied) > 1:
        selected = next((n for n in tie_break_order if n in tied), sorted(tied)[0])
    else:
        selected = tied[0]

    return ReliabilitySelection(
        selected=selected,
        aurc_by_score=aurc_by_score,
        selected_on=selected_on,
        tie_break_order=tie_break_order,
        r1_r2_tied=r1_r2_tied,
        note="; ".join(notes),
    )
