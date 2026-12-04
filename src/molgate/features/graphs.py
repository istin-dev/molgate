"""PyTorch Geometric featurization.

Node features (docs/paper.tex IV.A), concatenated in this fixed order:
  atom type          one-hot over ATOM_TYPES + OTHER      (len(ATOM_TYPES)+1)
  formal charge      one-hot over FORMAL_CHARGES + OTHER  (len(FORMAL_CHARGES)+1)
  aromaticity        1 flag
  hybridization      one-hot over HYBRIDIZATIONS + OTHER  (len(HYBRIDIZATIONS)+1)
  ring membership    1 flag
  degree             one-hot over DEGREES + OTHER         (len(DEGREES)+1)
  total num H        one-hot over NUM_HS + OTHER          (len(NUM_HS)+1)

Edge features:
  bond type          one-hot over BOND_TYPES + OTHER      (len(BOND_TYPES)+1)
  conjugation        1 flag
  ring               1 flag

All backbones (GCN, GIN, GAT) use exactly this featurization so that the
comparison between them is a comparison of architectures only.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data

from ..data.standardize import mol_from_canonical

ATOM_TYPES: tuple[str, ...] = (
    "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se", "Na", "K",
    "Ca", "Mg", "Zn", "Fe", "Cu", "Mn", "Sn", "As", "Hg", "Cr", "Ni", "Cd",
    "Pb", "Al", "Li", "H",
)
FORMAL_CHARGES: tuple[int, ...] = (-2, -1, 0, 1, 2)
HYBRIDIZATIONS: tuple[Any, ...] = (
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    Chem.rdchem.HybridizationType.UNSPECIFIED,
)
DEGREES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
NUM_HS: tuple[int, ...] = (0, 1, 2, 3, 4)
BOND_TYPES: tuple[Any, ...] = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)

NODE_FEATURE_DIM = (
    (len(ATOM_TYPES) + 1)
    + (len(FORMAL_CHARGES) + 1)
    + 1
    + (len(HYBRIDIZATIONS) + 1)
    + 1
    + (len(DEGREES) + 1)
    + (len(NUM_HS) + 1)
)
EDGE_FEATURE_DIM = (len(BOND_TYPES) + 1) + 1 + 1


def _one_hot(value: Any, choices: Sequence[Any]) -> list[float]:
    """One-hot with a trailing OTHER slot, so unseen values are never dropped."""
    vec = [0.0] * (len(choices) + 1)
    try:
        vec[list(choices).index(value)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> list[float]:
    return (
        _one_hot(atom.GetSymbol(), ATOM_TYPES)
        + _one_hot(atom.GetFormalCharge(), FORMAL_CHARGES)
        + [1.0 if atom.GetIsAromatic() else 0.0]
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
        + [1.0 if atom.IsInRing() else 0.0]
        + _one_hot(atom.GetDegree(), DEGREES)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
    )


def bond_features(bond: Chem.Bond) -> list[float]:
    return (
        _one_hot(bond.GetBondType(), BOND_TYPES)
        + [1.0 if bond.GetIsConjugated() else 0.0]
        + [1.0 if bond.IsInRing() else 0.0]
    )


def mol_to_data(
    smiles: str,
    labels: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    *,
    inchikey: str = "",
) -> Data:
    """One molecule -> one PyG Data object.

    `labels` and `mask` are 1-D arrays of length n_tasks. The mask marks
    OBSERVED labels; the loss and metrics use it rather than the labels alone
    (hard rule 3).
    """
    mol = mol_from_canonical(smiles)

    x = torch.tensor(
        [atom_features(a) for a in mol.GetAtoms()], dtype=torch.float
    )
    if x.numel() == 0:  # defensive: standardization rejects 0-heavy-atom mols
        raise ValueError(f"Molecule {smiles!r} has no atoms to featurize.")

    src: list[int] = []
    dst: list[int] = []
    edge_attrs: list[list[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feats = bond_features(bond)
        # Undirected graph stored as two directed edges.
        src += [i, j]
        dst += [j, i]
        edge_attrs += [feats, feats]

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        # A single-atom molecule has no bonds; keep tensor shapes valid.
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.smiles = smiles
    data.inchikey = inchikey
    if labels is not None:
        data.y = torch.tensor(np.asarray(labels, dtype=np.float32)).view(1, -1)
    if mask is not None:
        data.label_mask = torch.tensor(np.asarray(mask, dtype=bool)).view(1, -1)
    return data


def frame_to_dataset(
    frame: Any, endpoints: list[str]
) -> tuple[list[Data], dict[str, Any]]:
    """Build a PyG dataset from a processed dataset frame.

    Molecules that fail featurization are COUNTED and reported, never dropped
    silently (PROJECT_RULES.md conventions).
    """
    from ..data.loading import label_matrix

    labels, mask = label_matrix(frame, endpoints)
    dataset: list[Data] = []
    failures: list[dict[str, str]] = []
    for i, row in enumerate(frame.itertuples()):
        try:
            dataset.append(
                mol_to_data(
                    row.smiles,
                    labels[i],
                    mask[i],
                    inchikey=getattr(row, "inchikey", ""),
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(
                {
                    "inchikey": str(getattr(row, "inchikey", "")),
                    "smiles": str(row.smiles),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
    report = {
        "n_input": int(len(frame)),
        "n_featurized": len(dataset),
        "n_failed": len(failures),
        "failures": failures,
        "node_feature_dim": NODE_FEATURE_DIM,
        "edge_feature_dim": EDGE_FEATURE_DIM,
    }
    return dataset, report
