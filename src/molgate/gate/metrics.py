"""Routing metrics and reference policies (docs/paper.tex V.C-V.D).

With F the FAST set, E the EVIDENCE set, n = |F| + |E| and errors the
misclassified molecules:

  coverage         = |F| / n
  retrieval rate   = |E| / n
  selective risk   = errors in F / |F|            (the fast path's error rate)
  error capture    = errors in E / all errors     (how many mistakes got review)
  error enrichment = (errors in E / |E|) / (all errors / n)

Only molecules with an OBSERVED label can be scored, because correctness is
undefined otherwise (hard rule 3). Every function reports how many molecules
it excluded for that reason.

Reference policies: no retrieval, always-on, random at a matched retrieval
rate (seeded and repeated), and oracle (routes exactly the misclassified
molecules).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .routing import EVIDENCE, FAST


def _prepare(
    routes: np.ndarray, errors: np.ndarray, mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, int]:
    r = np.asarray(routes, dtype=object).ravel()
    e = np.asarray(errors, dtype=float).ravel()
    if r.shape != e.shape:
        raise ValueError(
            f"routes has {r.size} entries but errors has {e.size}."
        )
    if mask is None:
        keep = np.ones(r.shape, dtype=bool)
    else:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.shape != r.shape:
            raise ValueError(f"mask shape {m.shape} does not match routes {r.shape}.")
        keep = m
    keep = keep & ~np.isnan(e)
    unknown = set(np.unique(r[keep]).tolist()) - {FAST, EVIDENCE}
    if unknown:
        raise ValueError(
            f"routes contains unexpected values {sorted(unknown)}; "
            f"expected only {FAST!r} and {EVIDENCE!r}."
        )
    return r[keep], e[keep].astype(bool), int((~keep).sum())


def routing_metrics(
    routes: np.ndarray,
    errors: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    policy_name: str = "gate",
) -> dict[str, Any]:
    """The five routing metrics for one policy, with exclusion counts."""
    r, e, n_excluded = _prepare(routes, errors, mask)
    n = int(r.size)
    if n == 0:
        return {
            "policy": policy_name,
            "value": "unavailable",
            "reason": "no molecules with an observed label",
            "n_excluded_unlabelled": n_excluded,
        }

    is_fast = r == FAST
    is_evidence = ~is_fast
    n_fast = int(is_fast.sum())
    n_evidence = int(is_evidence.sum())
    n_errors = int(e.sum())
    errors_fast = int((e & is_fast).sum())
    errors_evidence = int((e & is_evidence).sum())
    base_rate = n_errors / n

    selective_risk: float | dict[str, str]
    if n_fast == 0:
        selective_risk = {
            "value": "unavailable",
            "reason": "the fast path is empty under this policy",
        }
    else:
        selective_risk = errors_fast / n_fast

    error_capture: float | dict[str, str]
    if n_errors == 0:
        error_capture = {
            "value": "unavailable",
            "reason": "no misclassified molecules to capture",
        }
    else:
        error_capture = errors_evidence / n_errors

    enrichment: float | dict[str, str]
    if n_evidence == 0:
        enrichment = {
            "value": "unavailable",
            "reason": "nothing was routed to retrieval under this policy",
        }
    elif base_rate == 0:
        enrichment = {
            "value": "unavailable",
            "reason": "base error rate is zero; enrichment is undefined",
        }
    else:
        enrichment = (errors_evidence / n_evidence) / base_rate

    return {
        "policy": policy_name,
        "n_scored": n,
        "n_excluded_unlabelled": n_excluded,
        "n_fast": n_fast,
        "n_evidence": n_evidence,
        "n_errors": n_errors,
        "errors_fast": errors_fast,
        "errors_evidence": errors_evidence,
        "base_error_rate": base_rate,
        "coverage": n_fast / n,
        "retrieval_rate": n_evidence / n,
        "fast_path_selective_risk": selective_risk,
        "error_capture": error_capture,
        "error_enrichment": enrichment,
    }


# --- reference policies ---------------------------------------------------

def policy_no_retrieval(n: int) -> np.ndarray:
    """Everything takes the fast path; nothing is reviewed."""
    return np.full((n,), FAST, dtype=object)


def policy_always_on(n: int) -> np.ndarray:
    """Everything is routed to retrieval."""
    return np.full((n,), EVIDENCE, dtype=object)


def policy_random(n: int, retrieval_rate: float, seed: int) -> np.ndarray:
    """Route a seeded random subset of exactly round(rate * n) molecules."""
    if not 0.0 <= retrieval_rate <= 1.0:
        raise ValueError(f"retrieval_rate must be in [0, 1], got {retrieval_rate}.")
    routes = np.full((n,), FAST, dtype=object)
    k = int(round(retrieval_rate * n))
    if k > 0:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(n, size=min(k, n), replace=False)
        routes[chosen] = EVIDENCE
    return routes


def policy_oracle(errors: np.ndarray) -> np.ndarray:
    """Route exactly the misclassified molecules. An upper bound, not a rival.

    Requires ground-truth correctness, so it is computable only in evaluation
    and is never available at prediction time.
    """
    e = np.asarray(errors, dtype=float).ravel()
    return np.where(np.nan_to_num(e, nan=0.0).astype(bool), EVIDENCE, FAST).astype(object)


def random_policy_metrics(
    errors: np.ndarray,
    retrieval_rate: float,
    mask: np.ndarray | None = None,
    *,
    repeats: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Random routing repeated with distinct seeds; mean and sd per metric."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")
    n = int(np.asarray(errors).ravel().size)
    keys = (
        "coverage",
        "retrieval_rate",
        "fast_path_selective_risk",
        "error_capture",
        "error_enrichment",
    )
    collected: dict[str, list[float]] = {k: [] for k in keys}
    n_unavailable: dict[str, int] = {k: 0 for k in keys}

    for i in range(repeats):
        routes = policy_random(n, retrieval_rate, seed + i)
        m = routing_metrics(routes, errors, mask, policy_name="random")
        if m.get("value") == "unavailable":
            return {
                "policy": "random",
                "value": "unavailable",
                "reason": m.get("reason"),
                "repeats": repeats,
            }
        for k in keys:
            v = m[k]
            if isinstance(v, (int, float)):
                collected[k].append(float(v))
            else:
                n_unavailable[k] += 1

    out: dict[str, Any] = {
        "policy": "random",
        "repeats": repeats,
        "seed": seed,
        "matched_retrieval_rate": retrieval_rate,
    }
    for k in keys:
        vals = collected[k]
        if not vals:
            out[k] = {
                "value": "unavailable",
                "reason": f"undefined in all {repeats} repeats",
            }
        else:
            out[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n_usable_repeats": len(vals),
                "n_unavailable_repeats": n_unavailable[k],
            }
    return out


def compare_policies(
    routes: np.ndarray,
    errors: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    random_repeats: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """The gate against all four reference policies at a matched retrieval rate."""
    gate = routing_metrics(routes, errors, mask, policy_name="gate")
    n = int(np.asarray(routes).ravel().size)

    if gate.get("value") == "unavailable":
        matched_rate = 0.0
    else:
        matched_rate = float(gate["retrieval_rate"])

    return {
        "gate": gate,
        "no_retrieval": routing_metrics(
            policy_no_retrieval(n), errors, mask, policy_name="no_retrieval"
        ),
        "always_on": routing_metrics(
            policy_always_on(n), errors, mask, policy_name="always_on"
        ),
        "random": random_policy_metrics(
            errors, matched_rate, mask, repeats=random_repeats, seed=seed
        ),
        "oracle": routing_metrics(
            policy_oracle(errors), errors, mask, policy_name="oracle"
        ),
        "notes": [
            "oracle routing requires ground truth and is an upper bound, not a "
            "deployable policy",
            "random routing is matched to the gate's own retrieval rate",
        ],
    }
