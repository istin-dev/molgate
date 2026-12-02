"""Configuration loading with dotted-path access."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_MISSING = object()


class Config:
    """A read-mostly view over the YAML config with dotted-path access."""

    def __init__(self, data: dict[str, Any], source: Path | None = None) -> None:
        self._data = data
        self.source = source

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Config file not found: {p}. "
                f"Expected something like configs/default.yaml."
            )
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Config {p} did not parse to a mapping.")
        return cls(data, source=p)

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        """Fetch `a.b.c`. Raises KeyError if absent and no default is given."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is _MISSING:
                    raise KeyError(
                        f"Missing config key '{dotted}' in "
                        f"{self.source or '<in-memory config>'}."
                    )
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def __contains__(self, dotted: str) -> bool:
        return self.get(dotted, None) is not None

    def __repr__(self) -> str:
        return f"Config(source={self.source!r})"


def resolve_endpoints(cfg: Config) -> list[str]:
    """The endpoint list to model. Single-endpoint MVP, multitask path open."""
    multi = cfg.get("data.endpoints", None)
    if multi:
        if not isinstance(multi, list):
            raise ValueError("data.endpoints must be a list or null.")
        return list(multi)
    return [cfg.get("data.endpoint")]
