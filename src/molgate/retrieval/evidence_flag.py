"""The rule-based evidence flag (docs/paper.tex IV.E, eq. flag).

Among the neighbors with similarity >= s_min AND an observed label, let q be
the fraction whose label agrees with the model's predicted class:

  INSUFFICIENT  if |N_s| < m
  SUPPORTS      if q >= q_hi
  CONFLICTS     if q <= q_lo
  MIXED         otherwise

Neighbors that are similar enough but have no label for this endpoint cannot
agree or disagree, so they are excluded from m and q and reported separately
(hard rule 3, DEVIATIONS D-05).

The flag is ADVISORY. It never changes the prediction (hard rule 4): the
predicted class is an input here, never an output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

SUPPORTS = "SUPPORTS"
CONFLICTS = "CONFLICTS"
MIXED = "MIXED"
INSUFFICIENT = "INSUFFICIENT"
FLAGS = (SUPPORTS, CONFLICTS, MIXED, INSUFFICIENT)


@dataclass(frozen=True)
class EvidenceFlag:
    """The flag and the arithmetic behind it, so a reviewer can check it."""

    flag: str
    agreeing_fraction: float | None
    n_qualifying: int
    n_agreeing: int
    n_similar_unlabelled: int
    n_neighbors_considered: int
    parameters: dict[str, Any]
    explanation: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "flag": self.flag,
            "agreeing_fraction_q": self.agreeing_fraction,
            "n_qualifying_neighbors": self.n_qualifying,
            "n_agreeing": self.n_agreeing,
            "n_similar_but_unlabelled": self.n_similar_unlabelled,
            "n_neighbors_considered": self.n_neighbors_considered,
            "parameters": dict(self.parameters),
            "explanation": self.explanation,
            "advisory_only": True,
        }


def compute_flag(
    neighbors: Sequence[Any],
    predicted_class: int,
    *,
    s_min: float,
    m: int,
    q_hi: float,
    q_lo: float,
) -> EvidenceFlag:
    """Apply the flag rule to a list of `structural.Neighbor` objects."""
    if not 0.0 <= s_min <= 1.0:
        raise ValueError(f"s_min must be in [0, 1], got {s_min}.")
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}.")
    if not 0.0 <= q_lo <= q_hi <= 1.0:
        raise ValueError(
            f"q_lo <= q_hi must hold with both in [0, 1]; got q_lo={q_lo}, q_hi={q_hi}."
        )
    if predicted_class not in (0, 1):
        raise ValueError(f"predicted_class must be 0 or 1, got {predicted_class!r}.")

    params = {"s_min": s_min, "m": m, "q_hi": q_hi, "q_lo": q_lo}
    similar = [n for n in neighbors if float(n.similarity) >= s_min]
    qualifying = [n for n in similar if bool(n.label_observed)]
    n_similar_unlabelled = len(similar) - len(qualifying)

    if len(qualifying) < m:
        return EvidenceFlag(
            flag=INSUFFICIENT,
            agreeing_fraction=None,
            n_qualifying=len(qualifying),
            n_agreeing=0,
            n_similar_unlabelled=n_similar_unlabelled,
            n_neighbors_considered=len(neighbors),
            parameters=params,
            explanation=(
                f"only {len(qualifying)} labelled neighbor(s) at similarity "
                f">= {s_min}, fewer than the required m = {m}"
                + (
                    f" ({n_similar_unlabelled} similar neighbor(s) have no label "
                    f"for this endpoint and cannot agree or disagree)"
                    if n_similar_unlabelled
                    else ""
                )
            ),
        )

    n_agreeing = sum(1 for n in qualifying if int(float(n.label)) == int(predicted_class))
    q = n_agreeing / len(qualifying)

    if q >= q_hi:
        flag = SUPPORTS
        why = f"q = {q:.3f} >= q_hi = {q_hi}"
    elif q <= q_lo:
        flag = CONFLICTS
        why = f"q = {q:.3f} <= q_lo = {q_lo}"
    else:
        flag = MIXED
        why = f"q = {q:.3f} is between q_lo = {q_lo} and q_hi = {q_hi}"

    return EvidenceFlag(
        flag=flag,
        agreeing_fraction=q,
        n_qualifying=len(qualifying),
        n_agreeing=n_agreeing,
        n_similar_unlabelled=n_similar_unlabelled,
        n_neighbors_considered=len(neighbors),
        parameters=params,
        explanation=(
            f"{n_agreeing} of {len(qualifying)} labelled neighbor(s) at "
            f"similarity >= {s_min} agree with the predicted class "
            f"{predicted_class}; {why}"
        ),
    )


def flag_from_config(neighbors: Sequence[Any], predicted_class: int, cfg: Any) -> EvidenceFlag:
    node = "retrieval.structural"
    return compute_flag(
        neighbors,
        predicted_class,
        s_min=float(cfg.get(f"{node}.s_min", 0.4)),
        m=int(cfg.get(f"{node}.m", 3)),
        q_hi=float(cfg.get(f"{node}.q_hi", 0.75)),
        q_lo=float(cfg.get(f"{node}.q_lo", 0.25)),
    )
