"""Gate threshold selection, on VALIDATION DATA ONLY.

Two documented modes (docs/paper.tex IV.C):

budget
    tau = the rho_target empirical quantile of validation reliability scores,
    so that about rho_target of molecules fall below tau and are routed to
    retrieval.

    NOTE: the original brief wrote this as the (1 - rho_target) quantile, which
    contradicts its own description of rho_target as a *retrieval budget* --
    that formula makes rho_target the coverage instead. The name is followed
    here, not the formula. See docs/DEVIATIONS.md D-13.

risk_target
    tau = the smallest threshold whose upper Clopper-Pearson bound on the
    validation fast-path error rate is at most alpha. If no threshold
    qualifies, the mode is INFEASIBLE: tau is recorded as "unavailable" with
    that reason and the configured fallback mode is used instead
    (DEVIATIONS D-03).

Hard rule 2: these functions must never be given test data. `select_threshold`
takes arrays rather than a split name precisely so the single caller (the
`route` stage) is auditable.

The Clopper-Pearson bound uses `scipy.stats.beta`, which is already installed
as a scikit-learn dependency; no new dependency is introduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import beta as _beta

MODES = ("budget", "risk_target")


def clopper_pearson_upper(
    n_errors: int, n_total: int, confidence_level: float = 0.95
) -> float:
    """Upper one-sided Clopper-Pearson bound on an error rate.

    Returns 1.0 when there is no data to bound, which is the conservative
    answer (an unbounded error rate never satisfies a risk target).
    """
    if n_total <= 0:
        return 1.0
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}."
        )
    if n_errors < 0 or n_errors > n_total:
        raise ValueError(
            f"n_errors must be in [0, n_total]; got {n_errors} of {n_total}."
        )
    if n_errors == n_total:
        return 1.0
    delta = 1.0 - confidence_level
    return float(_beta.ppf(1.0 - delta, n_errors + 1, n_total - n_errors))


@dataclass(frozen=True)
class ThresholdResult:
    """The chosen tau plus every fact needed to justify it in the run record."""

    tau: float | dict[str, str]
    mode_requested: str
    mode_used: str
    selected_on: str
    n_validation: int
    achieved_retrieval_rate: float | None
    fast_path_errors: int | None
    fast_path_n: int | None
    fast_path_error_upper_bound: float | None
    parameters: dict[str, Any]
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "tau": self.tau,
            "mode_requested": self.mode_requested,
            "mode_used": self.mode_used,
            "selected_on": self.selected_on,
            "n_validation": self.n_validation,
            "achieved_retrieval_rate": self.achieved_retrieval_rate,
            "fast_path_errors": self.fast_path_errors,
            "fast_path_n": self.fast_path_n,
            "fast_path_error_upper_bound": self.fast_path_error_upper_bound,
            "parameters": dict(self.parameters),
            "note": self.note,
        }

    @property
    def tau_value(self) -> float:
        """Numeric tau. Raises if the selection was unavailable."""
        if isinstance(self.tau, dict):
            raise ValueError(
                f"tau is unavailable: {self.tau.get('reason', 'unknown reason')}."
            )
        return float(self.tau)


def _clean(
    reliability: np.ndarray, errors: np.ndarray | None, mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    rel = np.asarray(reliability, dtype=float).ravel()
    keep = np.isfinite(rel)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.shape != rel.shape:
            raise ValueError(
                f"mask shape {m.shape} does not match reliability {rel.shape}."
            )
        keep = keep & m
    err = None
    if errors is not None:
        e = np.asarray(errors, dtype=float).ravel()
        if e.shape != rel.shape:
            raise ValueError(
                f"errors shape {e.shape} does not match reliability {rel.shape}."
            )
        err = e[keep]
    return rel[keep], err


def threshold_by_budget(
    reliability: np.ndarray,
    *,
    rho_target: float,
    mask: np.ndarray | None = None,
    selected_on: str = "validation",
) -> ThresholdResult:
    """tau = the rho_target quantile of validation reliability scores.

    This routes approximately `rho_target` of molecules (the least reliable) to
    the evidence path, which is what a "retrieval budget" means (DEVIATIONS D-13).
    """
    if not 0.0 <= rho_target <= 1.0:
        raise ValueError(f"gate.rho_target must be in [0, 1], got {rho_target}.")
    rel, _ = _clean(reliability, None, mask)
    n = int(rel.size)
    if n == 0:
        return ThresholdResult(
            tau={"value": "unavailable", "reason": "no usable validation reliability scores"},
            mode_requested="budget",
            mode_used="budget",
            selected_on=selected_on,
            n_validation=0,
            achieved_retrieval_rate=None,
            fast_path_errors=None,
            fast_path_n=None,
            fast_path_error_upper_bound=None,
            parameters={"rho_target": rho_target},
            note="budget mode needs at least one validation molecule",
        )
    tau = float(np.quantile(rel, rho_target))
    achieved = float(np.mean(rel < tau))
    note = ""
    if abs(achieved - rho_target) > 0.05:
        note = (
            f"achieved validation retrieval rate {achieved:.3f} differs from the "
            f"target {rho_target:.3f}; reliability scores are heavily tied at "
            f"this sample size"
        )
    return ThresholdResult(
        tau=tau,
        mode_requested="budget",
        mode_used="budget",
        selected_on=selected_on,
        n_validation=n,
        achieved_retrieval_rate=achieved,
        fast_path_errors=None,
        fast_path_n=None,
        fast_path_error_upper_bound=None,
        parameters={"rho_target": rho_target},
        note=note,
    )


def threshold_by_risk_target(
    reliability: np.ndarray,
    errors: np.ndarray,
    *,
    alpha: float,
    confidence_level: float = 0.95,
    mask: np.ndarray | None = None,
    selected_on: str = "validation",
) -> ThresholdResult:
    """Smallest tau whose Clopper-Pearson upper bound on fast-path error <= alpha.

    `errors` is 1 where the calibrated prediction is wrong, 0 where right, for
    the SAME molecules as `reliability`. Only molecules with an observed label
    can contribute, so pass `mask`.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"gate.alpha must be in (0, 1), got {alpha}.")
    rel, err = _clean(reliability, errors, mask)
    n = int(rel.size)
    params = {"alpha": alpha, "confidence_level": confidence_level}

    if n == 0 or err is None:
        return ThresholdResult(
            tau={"value": "unavailable", "reason": "no labelled validation molecules"},
            mode_requested="risk_target",
            mode_used="risk_target",
            selected_on=selected_on,
            n_validation=0,
            achieved_retrieval_rate=None,
            fast_path_errors=None,
            fast_path_n=None,
            fast_path_error_upper_bound=None,
            parameters=params,
            note="risk-target mode needs labelled validation molecules",
        )

    # Candidate thresholds are the observed scores, ascending; the smallest
    # qualifying tau keeps the largest fast path.
    candidates = np.unique(rel)
    for tau in candidates:
        fast = rel >= tau
        n_fast = int(fast.sum())
        if n_fast == 0:
            continue
        n_err = int(err[fast].sum())
        bound = clopper_pearson_upper(n_err, n_fast, confidence_level)
        if bound <= alpha:
            return ThresholdResult(
                tau=float(tau),
                mode_requested="risk_target",
                mode_used="risk_target",
                selected_on=selected_on,
                n_validation=n,
                achieved_retrieval_rate=float(np.mean(rel < tau)),
                fast_path_errors=n_err,
                fast_path_n=n_fast,
                fast_path_error_upper_bound=float(bound),
                parameters=params,
                note="",
            )

    # Infeasible.
    tightest = candidates[-1]
    fast = rel >= tightest
    n_fast = int(fast.sum())
    n_err = int(err[fast].sum())
    return ThresholdResult(
        tau={
            "value": "unavailable",
            "reason": (
                f"risk_target_infeasible: no threshold achieves a "
                f"{confidence_level:.0%} Clopper-Pearson upper bound <= "
                f"{alpha} on validation fast-path error (tightest threshold "
                f"{float(tightest):.4f} gives "
                f"{clopper_pearson_upper(n_err, n_fast, confidence_level):.4f} "
                f"over {n_fast} molecule(s))"
            ),
        },
        mode_requested="risk_target",
        mode_used="risk_target",
        selected_on=selected_on,
        n_validation=n,
        achieved_retrieval_rate=None,
        fast_path_errors=n_err,
        fast_path_n=n_fast,
        fast_path_error_upper_bound=float(
            clopper_pearson_upper(n_err, n_fast, confidence_level)
        ),
        parameters=params,
        note=(
            "risk target infeasible at this validation size; a Clopper-Pearson "
            "bound cannot be tightened below alpha with so few molecules"
        ),
    )


def select_threshold(
    reliability: np.ndarray,
    errors: np.ndarray,
    *,
    mode: str,
    rho_target: float,
    alpha: float,
    confidence_level: float = 0.95,
    infeasible_fallback: str = "budget",
    mask: np.ndarray | None = None,
    selected_on: str = "validation",
) -> ThresholdResult:
    """Dispatch to the configured mode, falling back if risk_target is infeasible."""
    if mode not in MODES:
        raise ValueError(f"gate.mode must be one of {MODES}, got {mode!r}.")

    if mode == "budget":
        return threshold_by_budget(
            reliability, rho_target=rho_target, mask=mask, selected_on=selected_on
        )

    result = threshold_by_risk_target(
        reliability,
        errors,
        alpha=alpha,
        confidence_level=confidence_level,
        mask=mask,
        selected_on=selected_on,
    )
    if not isinstance(result.tau, dict):
        return result

    if infeasible_fallback not in MODES:
        raise ValueError(
            f"gate.infeasible_fallback must be one of {MODES}, "
            f"got {infeasible_fallback!r}."
        )
    if infeasible_fallback == "risk_target":
        return result  # nothing to fall back to

    fallback = threshold_by_budget(
        reliability, rho_target=rho_target, mask=mask, selected_on=selected_on
    )
    reason = str(result.tau.get("reason", "risk_target_infeasible"))
    return ThresholdResult(
        tau=fallback.tau,
        mode_requested="risk_target",
        mode_used="budget",
        selected_on=selected_on,
        n_validation=fallback.n_validation,
        achieved_retrieval_rate=fallback.achieved_retrieval_rate,
        fast_path_errors=result.fast_path_errors,
        fast_path_n=result.fast_path_n,
        fast_path_error_upper_bound=result.fast_path_error_upper_bound,
        parameters={
            "alpha": alpha,
            "confidence_level": confidence_level,
            "rho_target": rho_target,
            "fallback_from": "risk_target",
        },
        note=f"fell back to budget mode. {reason}",
    )


def threshold_from_config(
    reliability: np.ndarray,
    errors: np.ndarray,
    cfg: Any,
    *,
    mask: np.ndarray | None = None,
) -> ThresholdResult:
    return select_threshold(
        reliability,
        errors,
        mode=str(cfg.get("gate.mode", "budget")),
        rho_target=float(cfg.get("gate.rho_target", 0.3)),
        alpha=float(cfg.get("gate.alpha", 0.1)),
        confidence_level=float(cfg.get("gate.confidence_level", 0.95)),
        infeasible_fallback=str(cfg.get("gate.infeasible_fallback", "budget")),
        mask=mask,
        selected_on="validation",
    )
