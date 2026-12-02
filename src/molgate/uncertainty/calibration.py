"""Temperature scaling, fitted on the VALIDATION split only.

Hard rule 2: no test example may influence the temperature. `fit_temperature`
takes arrays, and the only caller that supplies them is the `calibrate` stage,
which reads the validation split. The fitted value is written to the run
record.

A single scalar temperature T > 0 is found by minimising masked negative
log-likelihood of sigmoid(logit / T).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class CalibrationResult:
    """The fitted temperature and enough detail to audit the fit."""

    temperature: float
    method: str
    fitted_on: str
    n_examples: int
    nll_before: float | None
    nll_after: float | None
    converged: bool
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "method": self.method,
            "fitted_on": self.fitted_on,
            "n_examples": self.n_examples,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
            "converged": self.converged,
            "note": self.note,
        }


def _masked_nll(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    per = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    denom = mask.sum()
    if denom.item() == 0:
        return torch.tensor(float("nan"))
    return (per * mask).sum() / denom


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    *,
    max_iter: int = 200,
    lr: float = 0.01,
    fitted_on: str = "validation",
) -> CalibrationResult:
    """Fit one scalar temperature by masked NLL on the given (validation) data.

    Returns T = 1.0 with an explanatory note when the fit is not possible, so
    the pipeline continues with an uncalibrated-but-honest temperature rather
    than a silently wrong one.
    """
    logits = np.asarray(logits, dtype=float).ravel()
    targets = np.asarray(targets, dtype=float).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if not (logits.shape == targets.shape == mask.shape):
        raise ValueError(
            f"logits {logits.shape}, targets {targets.shape} and mask "
            f"{mask.shape} must all have the same shape."
        )

    keep = mask & ~np.isnan(targets)
    n = int(keep.sum())
    if n == 0:
        return CalibrationResult(
            temperature=1.0,
            method="temperature",
            fitted_on=fitted_on,
            n_examples=0,
            nll_before=None,
            nll_after=None,
            converged=False,
            note=(
                "no observed labels on the calibration split; temperature left "
                "at 1.0 (uncalibrated)"
            ),
        )
    if np.unique(targets[keep]).size < 2:
        return CalibrationResult(
            temperature=1.0,
            method="temperature",
            fitted_on=fitted_on,
            n_examples=n,
            nll_before=None,
            nll_after=None,
            converged=False,
            note=(
                "calibration split is one-class; a temperature fitted on it "
                "would diverge, so it is left at 1.0 (uncalibrated)"
            ),
        )

    z = torch.tensor(logits[keep], dtype=torch.float64)
    y = torch.tensor(targets[keep], dtype=torch.float64)
    m = torch.ones_like(y)

    nll_before = float(_masked_nll(z, y, m))

    # Optimise log_t so that T = exp(log_t) stays strictly positive.
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=lr, max_iter=int(max_iter))

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = _masked_nll(z / torch.exp(log_t), y, m)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)  # type: ignore[arg-type]
        converged = True
        note = ""
    except Exception as exc:  # noqa: BLE001 - optimiser failure must not crash a run
        converged = False
        note = f"LBFGS failed ({type(exc).__name__}: {exc}); temperature left at 1.0"
        return CalibrationResult(
            temperature=1.0,
            method="temperature",
            fitted_on=fitted_on,
            n_examples=n,
            nll_before=nll_before,
            nll_after=nll_before,
            converged=False,
            note=note,
        )

    temperature = float(torch.exp(log_t.detach()).item())
    if not np.isfinite(temperature) or temperature <= 0:
        return CalibrationResult(
            temperature=1.0,
            method="temperature",
            fitted_on=fitted_on,
            n_examples=n,
            nll_before=nll_before,
            nll_after=nll_before,
            converged=False,
            note=f"fit produced a non-positive temperature ({temperature}); left at 1.0",
        )

    nll_after = float(_masked_nll(z / temperature, y, m))
    if nll_after > nll_before:
        note = (
            f"fitted temperature {temperature:.4f} did not improve NLL "
            f"({nll_before:.4f} -> {nll_after:.4f}); kept anyway for honesty, "
            f"inspect the calibration split size"
        )

    return CalibrationResult(
        temperature=temperature,
        method="temperature",
        fitted_on=fitted_on,
        n_examples=n,
        nll_before=nll_before,
        nll_after=nll_after,
        converged=converged,
        note=note,
    )


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Calibrated probabilities. Works on any logit array shape."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    z = np.asarray(logits, dtype=float) / float(temperature)
    return 1.0 / (1.0 + np.exp(-z))
