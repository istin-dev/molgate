"""Shared test fixtures. Everything here is synthetic FIXTURE data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from molgate.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURE_CSV = FIXTURE_DIR / "tox21_fixture.csv"
FIXTURE_CORPUS = FIXTURE_DIR / "literature_fixture.jsonl"
FIXTURE_SYNONYMS = FIXTURE_DIR / "synonyms_fixture.json"


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    return FIXTURE_DIR


@pytest.fixture
def fixture_config(tmp_path: Path) -> Config:
    """The fixture config, redirected so each test writes to its own tmp dir."""
    cfg = Config.load(REPO_ROOT / "configs" / "fixture.yaml")
    cfg.set("data.raw_csv", str(FIXTURE_CSV))
    cfg.set("data.processed_dir", str(tmp_path / "processed"))
    cfg.set("split.assignments_file", str(tmp_path / "processed" / "split.csv"))
    cfg.set("run.output_root", str(tmp_path / "runs"))
    cfg.set("gnn.checkpoint_dir", str(tmp_path / "checkpoints"))
    cfg.set("retrieval.literature.corpus_path", str(FIXTURE_CORPUS))
    cfg.set("retrieval.literature.synonyms_path", str(FIXTURE_SYNONYMS))
    return cfg


@pytest.fixture
def default_config() -> Config:
    return Config.load(REPO_ROOT / "configs" / "default.yaml")


@pytest.fixture
def tiny_frame() -> pd.DataFrame:
    """A hand-made frame with an endpoint column and deliberate missing labels."""
    return pd.DataFrame(
        {
            "inchikey": [f"KEY{i:02d}-FIXTURE-N" for i in range(8)],
            "smiles": [
                "CCO",
                "c1ccccc1",
                "Cc1ccccc1",
                "Oc1ccccc1",
                "Nc1ccccc1",
                "Clc1ccccc1",
                "c1ccc2ccccc2c1",
                "C1CCCCC1",
            ],
            "mol_ids": [f"FIX{i:04d}" for i in range(8)],
            "NR-AhR": [0.0, 1.0, 1.0, float("nan"), 0.0, 1.0, float("nan"), 0.0],
        }
    )
