"""Run records: output directory, config snapshot, versions, metrics.

Hard rule 1: every run is tagged with `data_source`. Fixture runs carry the
FIXTURE warning everywhere they are reported.
Hard rule 6: nothing from the environment that looks like a key is ever written.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from . import FIXTURE_WARNING
from .config import Config

FIXTURE = "fixture"
TOX21 = "tox21"


def detect_data_source(cfg: Config) -> str:
    """Decide whether this run uses fixture data or real Tox21 data.

    Explicit `data.data_source` wins. Otherwise a raw CSV path under a
    `fixture`-named directory is treated as fixture data. Defaulting to
    fixture is the safe direction: a real run must be unambiguous.
    """
    explicit = cfg.get("data.data_source", None)
    if explicit is not None:
        if explicit not in (FIXTURE, TOX21):
            raise ValueError(
                f"data.data_source must be '{FIXTURE}' or '{TOX21}', got {explicit!r}."
            )
        return str(explicit)
    raw = str(cfg.get("data.raw_csv", "")).replace("\\", "/").lower()
    if "fixture" in raw:
        return FIXTURE
    return TOX21


def is_fixture(data_source: str) -> bool:
    return data_source == FIXTURE


def fixture_banner(data_source: str) -> str:
    """The line every report, CLI output and table must print for a fixture run."""
    if is_fixture(data_source):
        return FIXTURE_WARNING
    return ""


def unavailable(reason: str) -> dict[str, str]:
    """A metric that could not be computed. Never zero, never omitted."""
    return {"value": "unavailable", "reason": reason}


def not_run(reason: str) -> dict[str, str]:
    """A metric that was not attempted."""
    return {"value": "not run", "reason": reason}


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
        return "unavailable: not a git repository or no commits"
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        return f"unavailable: {type(exc).__name__}"


def _version_of(module_name: str) -> str:
    try:
        mod = __import__(module_name)
    except Exception as exc:  # noqa: BLE001 - optional dependency
        return f"not installed ({type(exc).__name__})"
    return str(getattr(mod, "__version__", "unknown"))


def collect_versions() -> dict[str, str]:
    """Environment provenance. Contains no secrets and no user paths."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": _version_of("torch"),
        "torch_geometric": _version_of("torch_geometric"),
        "rdkit": _version_of("rdkit"),
        "sklearn": _version_of("sklearn"),
        "xgboost": _version_of("xgboost"),
        "numpy": _version_of("numpy"),
        "pandas": _version_of("pandas"),
        "git_commit": _git_commit(),
    }


def make_run_id(stage: str, cfg: Config) -> str:
    configured = cfg.get("run.run_id", None)
    if configured:
        return str(configured)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stage}-{stamp}"


class RunRecord:
    """One `outputs/runs/<run_id>/` directory and the files inside it."""

    def __init__(self, stage: str, cfg: Config, run_id: str | None = None) -> None:
        self.stage = stage
        self.cfg = cfg
        self.run_id = run_id or make_run_id(stage, cfg)
        self.data_source = detect_data_source(cfg)
        root = Path(cfg.get("run.output_root", "outputs/runs"))
        self.dir = root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._metrics: dict[str, Any] = {}

    # -- provenance -------------------------------------------------------
    def snapshot(self) -> None:
        """Write config.yaml and versions.json."""
        with (self.dir / "config.yaml").open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.cfg.as_dict(), fh, sort_keys=False)
        with (self.dir / "versions.json").open("w", encoding="utf-8") as fh:
            json.dump(collect_versions(), fh, indent=2)

    # -- metrics ----------------------------------------------------------
    def base_metrics(self) -> dict[str, Any]:
        """The fields every metrics.json must carry (PROJECT_RULES.md run records)."""
        return {
            "data_source": self.data_source,
            "fixture_warning": fixture_banner(self.data_source) or None,
            "stage": self.stage,
            "run_id": self.run_id,
            "endpoint": self.cfg.get("data.endpoint"),
            "dataset_version": self.cfg.get("data.dataset_version", "unset"),
            "split_seed": self.cfg.get("split.seed"),
            "split_method": self.cfg.get("split.method"),
            "seed_variation": "model_init_only",
            "calibration_method": self.cfg.get("calibration.method"),
            "gate_threshold": "not run",
            "gate_threshold_mode": self.cfg.get("gate.mode"),
            "retrieval_settings": {
                "structural": self.cfg.get("retrieval.structural", {}),
                "literature_retriever": self.cfg.get(
                    "retrieval.literature.retriever", "none"
                ),
                "literature_top_k": self.cfg.get("retrieval.literature.top_k", 0),
                "literature_min_score": self.cfg.get(
                    "retrieval.literature.min_score", 0
                ),
            },
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(
                timespec="seconds"
            ),
        }

    def update_metrics(self, payload: dict[str, Any]) -> None:
        self._metrics.update(payload)

    def write_metrics(self) -> Path:
        """Merge base fields under the payload and write metrics.json."""
        merged = self.base_metrics()
        merged.update(self._metrics)
        # data_source is never overridable by a caller.
        merged["data_source"] = self.data_source
        merged["fixture_warning"] = fixture_banner(self.data_source) or None
        path = self.dir / "metrics.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=2, default=str)
        return path

    def write_json(self, name: str, payload: Any) -> Path:
        path = self.dir / name
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        return path

    def write_table(self, name: str, frame: Any) -> Path:
        path = self.dir / name
        frame.to_csv(path, index=False)
        return path

    def banner(self) -> str:
        warn = fixture_banner(self.data_source)
        if warn:
            return f"[{warn}] run_id={self.run_id} dir={self.dir}"
        return f"run_id={self.run_id} dir={self.dir}"


def load_metrics(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "metrics.json" if Path(run_dir).is_dir() else Path(run_dir)
    if not path.is_file():
        raise FileNotFoundError(f"No metrics.json at {path}.")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def latest_run(output_root: str | Path, stage: str | None = None) -> Path:
    """Most recent run directory, optionally filtered by stage prefix."""
    root = Path(output_root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"No run output directory at {root}. Run an earlier stage first."
        )
    candidates = [p for p in root.iterdir() if p.is_dir()]
    if stage:
        candidates = [p for p in candidates if p.name.startswith(f"{stage}-")]
    if not candidates:
        where = f" for stage '{stage}'" if stage else ""
        raise FileNotFoundError(
            f"No run directories found in {root}{where}. Run that stage first."
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)
