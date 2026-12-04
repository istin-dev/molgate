"""Structural evidence: Tanimoto neighbors from a TRAINING-ONLY index.

Leakage controls (hard rule 2):
  * The index is built from the train split only. `StructuralIndex.build`
    refuses any frame that contains a validation or test molecule.
  * At query time, every index record whose InChIKey equals the query's is
    excluded, so a molecule can never retrieve itself.
  * The fingerprint type is chosen on VALIDATION ONLY, by neighbor-label
    AUROC over the candidate set.

Hard rule 5: every neighbor carries an identifier (InChIKey and mol_ids).
Hard rule 4: nothing here returns or modifies a prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..config import Config
from ..data.split import murcko_scaffold
from ..eval.metrics import roc_auc
from ..features.fingerprints import (
    FingerprintSpec,
    bitvects_from_smiles,
    bulk_tanimoto,
    fingerprint_bitvect,
    spec_from_name,
)
from ..data.standardize import mol_from_canonical

NO_NEIGHBOURS = "no suitable source found"


@dataclass(frozen=True)
class Neighbor:
    """One retrieved training molecule. Always identified."""

    inchikey: str
    mol_ids: str
    smiles: str
    similarity: float
    label: float | None          # None means not measured for this endpoint
    label_observed: bool
    scaffold_match: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "inchikey": self.inchikey,
            "mol_ids": self.mol_ids,
            "smiles": self.smiles,
            "tanimoto_similarity": round(float(self.similarity), 6),
            "endpoint_label": self.label if self.label_observed else "not measured",
            "label_observed": self.label_observed,
            "scaffold_match": self.scaffold_match,
        }


@dataclass
class StructuralResult:
    """The structural channel's output for one query. Separate from literature."""

    query_inchikey: str
    neighbors: list[Neighbor]
    fingerprint: dict[str, Any]
    index_size: int
    n_excluded_same_inchikey: int
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "channel": "structural",
            "query_inchikey": self.query_inchikey,
            "fingerprint": self.fingerprint,
            "index_size": self.index_size,
            "index_split": "train",
            "n_excluded_same_inchikey": self.n_excluded_same_inchikey,
            "n_neighbors": len(self.neighbors),
            "neighbors": [n.as_dict() for n in self.neighbors],
            "message": self.message or ("" if self.neighbors else NO_NEIGHBOURS),
        }


class StructuralIndex:
    """Fingerprint index over training molecules."""

    def __init__(
        self,
        frame: pd.DataFrame,
        endpoint: str,
        spec: FingerprintSpec,
        *,
        include_chirality: bool = False,
    ) -> None:
        required = {"inchikey", "smiles", endpoint}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Index frame is missing column(s): {sorted(missing)}.")
        self.endpoint = endpoint
        self.spec = spec
        self.frame = frame.reset_index(drop=True)
        self.inchikeys = self.frame["inchikey"].astype(str).tolist()
        self.smiles = self.frame["smiles"].astype(str).tolist()
        self.mol_ids = (
            self.frame["mol_ids"].astype(str).tolist()
            if "mol_ids" in self.frame.columns
            else list(self.inchikeys)
        )
        self.labels = self.frame[endpoint].to_numpy(dtype=float)
        self.bitvects = bitvects_from_smiles(self.smiles, spec)
        self.scaffolds = [
            murcko_scaffold(s, include_chirality=include_chirality) for s in self.smiles
        ]

    @classmethod
    def build(
        cls,
        frame: pd.DataFrame,
        endpoint: str,
        spec: FingerprintSpec,
        *,
        expect_split: str = "train",
        include_chirality: bool = False,
    ) -> "StructuralIndex":
        """Build the index, refusing anything that is not the training split."""
        if "split" in frame.columns:
            present = set(frame["split"].astype(str).unique())
            disallowed = present - {expect_split}
            if disallowed:
                raise ValueError(
                    f"The structural index may contain {expect_split} molecules "
                    f"only, but the frame also contains {sorted(disallowed)}. "
                    f"This would leak held-out data into retrieval "
                    f"(PROJECT_RULES.md hard rule 2)."
                )
        return cls(frame, endpoint, spec, include_chirality=include_chirality)

    def __len__(self) -> int:
        return len(self.inchikeys)

    def query(
        self,
        smiles: str,
        *,
        query_inchikey: str = "",
        top_k: int = 5,
        include_chirality: bool = False,
    ) -> StructuralResult:
        """Top-k neighbors by Tanimoto, excluding the query's own InChIKey."""
        if top_k < 1:
            raise ValueError(f"retrieval.structural.top_k must be >= 1, got {top_k}.")
        mol = mol_from_canonical(smiles)
        query_bv = fingerprint_bitvect(mol, self.spec)
        sims = bulk_tanimoto(query_bv, self.bitvects)

        keys = np.asarray(self.inchikeys, dtype=object)
        excluded = (keys == query_inchikey) if query_inchikey else np.zeros(len(keys), bool)
        n_excluded = int(excluded.sum())

        eligible = np.flatnonzero(~excluded)
        if eligible.size == 0:
            return StructuralResult(
                query_inchikey=query_inchikey,
                neighbors=[],
                fingerprint=self.spec.as_dict(),
                index_size=len(self),
                n_excluded_same_inchikey=n_excluded,
                message=NO_NEIGHBOURS,
            )

        # Descending similarity, ties broken by index for determinism.
        order = eligible[np.lexsort((eligible, -sims[eligible]))][:top_k]
        query_scaffold = murcko_scaffold(smiles, include_chirality=include_chirality)

        neighbors: list[Neighbor] = []
        for i in order:
            label = self.labels[i]
            observed = bool(not np.isnan(label))
            neighbors.append(
                Neighbor(
                    inchikey=self.inchikeys[i],
                    mol_ids=self.mol_ids[i],
                    smiles=self.smiles[i],
                    similarity=float(sims[i]),
                    label=float(label) if observed else None,
                    label_observed=observed,
                    scaffold_match=bool(
                        query_scaffold != "" and self.scaffolds[i] == query_scaffold
                    ),
                )
            )

        return StructuralResult(
            query_inchikey=query_inchikey,
            neighbors=neighbors,
            fingerprint=self.spec.as_dict(),
            index_size=len(self),
            n_excluded_same_inchikey=n_excluded,
        )


# --- fingerprint selection, VALIDATION ONLY -------------------------------

@dataclass(frozen=True)
class FingerprintSelection:
    """Which fingerprint the structural channel uses, and the evidence for it."""

    selected: str
    auroc_by_candidate: dict[str, Any]
    selected_on: str = "validation"
    note: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "auroc_by_candidate": self.auroc_by_candidate,
            "selected_on": self.selected_on,
            "selection_criterion": "highest neighbor-label AUROC",
            "note": self.note,
            "details": dict(self.details),
        }


def neighbor_label_score(
    index: StructuralIndex,
    val_frame: pd.DataFrame,
    *,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Similarity-weighted neighbor-label prediction for each validation molecule.

    Returns (scores, labels, mask). The score is the similarity-weighted mean
    label over the top-k neighbors that have an OBSERVED label (hard rule 3).
    Molecules with no usable neighbors get a score of 0.5 and are flagged in
    the mask as unusable, so they never silently count as a correct prediction.
    """
    scores = np.full(len(val_frame), 0.5, dtype=float)
    usable = np.zeros(len(val_frame), dtype=bool)
    labels = val_frame[index.endpoint].to_numpy(dtype=float)

    for i, row in enumerate(val_frame.itertuples()):
        result = index.query(
            row.smiles,
            query_inchikey=str(getattr(row, "inchikey", "")),
            top_k=top_k,
        )
        labelled = [n for n in result.neighbors if n.label_observed]
        if not labelled:
            continue
        weights = np.asarray([n.similarity for n in labelled], dtype=float)
        values = np.asarray([float(n.label) for n in labelled], dtype=float)
        total = float(weights.sum())
        scores[i] = float((weights * values).sum() / total) if total > 0 else float(values.mean())
        usable[i] = True

    mask = usable & ~np.isnan(labels)
    return scores, labels, mask


def select_fingerprint(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    endpoint: str,
    cfg: Config,
) -> FingerprintSelection:
    """Choose the retrieval fingerprint on VALIDATION ONLY (hard rule 2)."""
    candidates = list(cfg.get("fingerprints.retrieval_candidates", ["ecfp4"]))
    top_k = int(cfg.get("retrieval.structural.top_k", 5))
    n_bits = int(cfg.get("fingerprints.baseline.n_bits", 2048))
    include_chirality = bool(cfg.get("split.include_chirality_in_scaffold", False))

    auroc_by_candidate: dict[str, Any] = {}
    details: dict[str, Any] = {}
    numeric: dict[str, float] = {}

    for name in candidates:
        spec = spec_from_name(name, n_bits=n_bits)
        index = StructuralIndex.build(
            train_frame, endpoint, spec, include_chirality=include_chirality
        )
        scores, labels, mask = neighbor_label_score(index, val_frame, top_k=top_k)
        value = roc_auc(labels, scores, mask)
        auroc_by_candidate[name] = value
        details[name] = {
            "n_usable_validation_molecules": int(mask.sum()),
            "n_validation_molecules": int(len(val_frame)),
            "fingerprint": spec.as_dict(),
        }
        if isinstance(value, float) and np.isfinite(value):
            numeric[name] = value

    if not numeric:
        fallback = candidates[0]
        return FingerprintSelection(
            selected=fallback,
            auroc_by_candidate=auroc_by_candidate,
            note=(
                "neighbor-label AUROC was unavailable for every candidate (the "
                "validation split is one-class, unlabelled, or has no usable "
                f"neighbors); fell back to the first candidate {fallback!r}, "
                "which is NOT a validated choice"
            ),
            details=details,
        )

    best = max(numeric.values())
    tied = sorted(n for n, v in numeric.items() if abs(v - best) <= 1e-12)
    selected = next((n for n in candidates if n in tied), tied[0])
    note = ""
    if len(tied) > 1:
        note = (
            f"candidates {tied} tied on validation AUROC; the config order broke "
            f"the tie, not evidence"
        )
    return FingerprintSelection(
        selected=selected,
        auroc_by_candidate=auroc_by_candidate,
        note=note,
        details=details,
    )


def build_index_from_config(
    train_frame: pd.DataFrame,
    endpoint: str,
    fingerprint_name: str,
    cfg: Config,
) -> StructuralIndex:
    spec = spec_from_name(
        fingerprint_name, n_bits=int(cfg.get("fingerprints.baseline.n_bits", 2048))
    )
    return StructuralIndex.build(
        train_frame,
        endpoint,
        spec,
        expect_split=str(cfg.get("retrieval.structural.index_split", "train")),
        include_chirality=bool(cfg.get("split.include_chirality_in_scaffold", False)),
    )
