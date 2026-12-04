"""RDKit fingerprints for the baselines and for structural retrieval.

Two outputs are needed:
  * dense numpy arrays, for scikit-learn and XGBoost;
  * RDKit bit vectors, for `BulkTanimotoSimilarity` (PROJECT_RULES.md stack default --
    no vector database is needed at Tox21 scale).

Supported kinds: ecfp (Morgan, radius/bits configurable), ecfp4, fcfp4,
atompair, maccs. The retrieval fingerprint is chosen on VALIDATION ONLY
(hard rule 2); see retrieval/structural.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from ..data.standardize import mol_from_canonical

# Canonical names used throughout the codebase and recorded in run records.
KINDS = ("ecfp", "ecfp4", "fcfp4", "atompair", "maccs")


@dataclass(frozen=True)
class FingerprintSpec:
    """A fully-specified, reproducible fingerprint definition."""

    kind: str
    radius: int = 2
    n_bits: int = 2048
    use_features: bool = False

    def describe(self) -> str:
        if self.kind == "maccs":
            return "maccs(167 keys)"
        if self.kind == "atompair":
            return f"atompair({self.n_bits} bits)"
        return (
            f"{self.kind}(radius={self.radius}, bits={self.n_bits}, "
            f"features={self.use_features})"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "radius": self.radius,
            "n_bits": self.n_bits,
            "use_features": self.use_features,
            "description": self.describe(),
        }


def spec_from_name(name: str, *, n_bits: int = 2048) -> FingerprintSpec:
    """Build a spec from one of the candidate names in the config."""
    key = name.lower()
    if key == "ecfp4":
        return FingerprintSpec("ecfp4", radius=2, n_bits=n_bits, use_features=False)
    if key == "fcfp4":
        return FingerprintSpec("fcfp4", radius=2, n_bits=n_bits, use_features=True)
    if key == "atompair":
        return FingerprintSpec("atompair", n_bits=n_bits)
    if key == "maccs":
        return FingerprintSpec("maccs", n_bits=167)
    if key == "ecfp":
        return FingerprintSpec("ecfp", radius=2, n_bits=n_bits)
    raise ValueError(f"Unknown fingerprint name {name!r}. Known: {KINDS}.")


def spec_from_config(node: dict) -> FingerprintSpec:
    """Build the baseline spec from the `fingerprints.baseline` config node."""
    kind = str(node.get("kind", "ecfp")).lower()
    if kind not in KINDS:
        raise ValueError(f"fingerprints.baseline.kind must be one of {KINDS}, got {kind!r}.")
    return FingerprintSpec(
        kind=kind,
        radius=int(node.get("radius", 2)),
        n_bits=int(node.get("n_bits", 2048)),
        use_features=bool(node.get("use_features", False)),
    )


def _generator(spec: FingerprintSpec):
    if spec.kind in ("ecfp", "ecfp4", "fcfp4"):
        invgen = (
            rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
            if spec.use_features
            else None
        )
        return rdFingerprintGenerator.GetMorganGenerator(
            radius=spec.radius,
            fpSize=spec.n_bits,
            atomInvariantsGenerator=invgen,
        )
    if spec.kind == "atompair":
        return rdFingerprintGenerator.GetAtomPairGenerator(fpSize=spec.n_bits)
    return None  # maccs has its own entry point


def fingerprint_bitvect(mol: Chem.Mol, spec: FingerprintSpec):
    """One RDKit ExplicitBitVect, suitable for BulkTanimotoSimilarity."""
    if spec.kind == "maccs":
        return MACCSkeys.GenMACCSKeys(mol)
    gen = _generator(spec)
    return gen.GetFingerprint(mol)


def bitvects_from_smiles(smiles: list[str], spec: FingerprintSpec) -> list:
    """Bit vectors for a list of already-standardized SMILES."""
    return [fingerprint_bitvect(mol_from_canonical(s), spec) for s in smiles]


def matrix_from_smiles(smiles: list[str], spec: FingerprintSpec) -> np.ndarray:
    """Dense uint8 matrix (n_molecules, n_bits) for scikit-learn / XGBoost."""
    vects = bitvects_from_smiles(smiles, spec)
    if not vects:
        return np.zeros((0, spec.n_bits), dtype=np.uint8)
    n_bits = vects[0].GetNumBits()
    out = np.zeros((len(vects), n_bits), dtype=np.uint8)
    for i, bv in enumerate(vects):
        arr = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, arr)
        out[i] = arr
    return out


def bulk_tanimoto(query_bv, index_bvs: list) -> np.ndarray:
    """Tanimoto similarity of one query against the whole index."""
    if not index_bvs:
        return np.zeros((0,), dtype=float)
    sims = DataStructs.BulkTanimotoSimilarity(query_bv, index_bvs)
    return np.asarray(sims, dtype=float)
