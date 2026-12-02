"""Summary providers.

The system must run end to end with no API key (hard rule 6). The default
provider is `TemplateProvider`, which uses no model and no network. The
optional `ApiProvider` reads its key from an environment variable, never logs
it, and never writes it to a run record.

Provider input is limited to `SummaryPayload` -- the prediction, calibrated
confidence, route, evidence flag, structural neighbor table, and retrieved
passages with identifiers (docs/paper.tex IV.E). Nothing else is passed, so a
provider cannot see labels, the test split, or raw corpus beyond what was
retrieved.

Hard rule 4: a provider returns TEXT. It cannot change the prediction, and
`SummaryPayload` is frozen to make that explicit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from .. import DISCLAIMER


@dataclass(frozen=True)
class SummaryPayload:
    """Everything a provider is allowed to see. Frozen: model output is read-only."""

    prediction: int
    calibrated_probability: float
    reliability: float
    reliability_score_name: str
    route: str
    evidence_flag: str
    flag_explanation: str
    endpoint: str
    structural_neighbors: list[dict[str, Any]] = field(default_factory=list)
    literature_passages: list[dict[str, Any]] = field(default_factory=list)
    structural_message: str = ""
    literature_message: str = ""
    data_source: str = "fixture"

    def allowed_identifiers(self) -> set[str]:
        """Every identifier a summary may cite. Anything else is fabricated."""
        ids = {str(p["passage_id"]) for p in self.literature_passages if p.get("passage_id")}
        ids |= {str(n["inchikey"]) for n in self.structural_neighbors if n.get("inchikey")}
        return ids

    def as_prompt_context(self) -> dict[str, Any]:
        """The serialisable view handed to an external model. No labels, no keys."""
        return {
            "endpoint": self.endpoint,
            "model_output": {
                "prediction": self.prediction,
                "calibrated_probability": round(float(self.calibrated_probability), 6),
                "reliability": round(float(self.reliability), 6),
                "reliability_score": self.reliability_score_name,
            },
            "route": self.route,
            "evidence_flag": self.evidence_flag,
            "flag_explanation": self.flag_explanation,
            "structural_neighbors": self.structural_neighbors,
            "literature_passages": self.literature_passages,
            "structural_message": self.structural_message,
            "literature_message": self.literature_message,
        }


class SummaryProvider:
    """Base class. Subclasses implement `generate`."""

    name = "base"
    requires_key = False

    def available(self) -> tuple[bool, str]:
        """Whether this provider can run now, and why not if it cannot."""
        return True, ""

    def generate(self, payload: SummaryPayload) -> str:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        ok, reason = self.available()
        return {"provider": self.name, "available": ok, "reason": reason}


SYSTEM_INSTRUCTIONS = (
    "You write a short evidence note for a chemist reviewing an in vitro assay "
    "prediction.\n"
    "Rules you must follow exactly:\n"
    "1. Do not change, re-state differently, or dispute the prediction, the "
    "calibrated probability, or the reliability score. They are fixed model "
    "output.\n"
    "2. Restate the evidence flag verbatim, exactly as given.\n"
    "3. Every factual sentence drawn from the literature must end with its "
    "identifier in square brackets, e.g. [P0003]. Use only identifiers from "
    "the supplied set. Never invent an identifier, a title, a DOI, or a "
    "finding.\n"
    "4. If the evidence flag is INSUFFICIENT or CONFLICTS, say so explicitly "
    "and do not imply the prediction is corroborated.\n"
    "5. If no literature was supplied, say that no suitable source was found. "
    "Do not substitute your own knowledge.\n"
    f"6. {DISCLAIMER}\n"
    "Write at most six sentences."
)


class ApiProvider(SummaryProvider):
    """Optional language-model provider.

    The key is read from the environment variable named in config
    (`explain.api.api_key_env`). It is never written to a log, a config
    snapshot, a report, or a run output (hard rule 6).
    """

    name = "api"
    requires_key = True

    def __init__(
        self,
        *,
        api_key_env: str = "MOLGATE_API_KEY",
        model: str = "claude-sonnet-5-5",
        max_tokens: int = 600,
        timeout_seconds: int = 30,
    ) -> None:
        self.api_key_env = api_key_env
        self.model = model
        self.max_tokens = int(max_tokens)
        self.timeout_seconds = int(timeout_seconds)

    def _key(self) -> str | None:
        value = os.environ.get(self.api_key_env, "").strip()
        return value or None

    def available(self) -> tuple[bool, str]:
        if self._key() is None:
            return False, (
                f"environment variable {self.api_key_env} is not set; the "
                f"template provider will be used instead"
            )
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, (
                "the `anthropic` package is not installed; it is an optional "
                "extra and the template provider will be used instead"
            )
        return True, ""

    def describe(self) -> dict[str, Any]:
        ok, reason = self.available()
        # The key itself is never included, only whether a variable is set.
        return {
            "provider": self.name,
            "available": ok,
            "reason": reason,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "api_key_present": self._key() is not None,
        }

    def generate(self, payload: SummaryPayload) -> str:
        key = self._key()
        if key is None:
            raise RuntimeError(
                f"{self.api_key_env} is not set. The API provider is optional; "
                f"use explain.provider: template to run without a key."
            )
        import json

        import anthropic

        client = anthropic.Anthropic(api_key=key, timeout=self.timeout_seconds)
        message = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_INSTRUCTIONS,
            messages=[
                {
                    "role": "user",
                    "content": json.dumps(payload.as_prompt_context(), indent=2),
                }
            ],
        )
        parts = [
            block.text for block in message.content if getattr(block, "type", "") == "text"
        ]
        return "\n".join(parts).strip()


def make_provider(cfg: Any) -> SummaryProvider:
    """Build the configured provider. Falls back to the template provider."""
    from .template import TemplateProvider

    kind = str(cfg.get("explain.provider", "template")).lower()
    if kind == "template":
        return TemplateProvider()
    if kind == "api":
        return ApiProvider(
            api_key_env=str(cfg.get("explain.api.api_key_env", "MOLGATE_API_KEY")),
            model=str(cfg.get("explain.api.model", "claude-sonnet-5-5")),
            max_tokens=int(cfg.get("explain.api.max_tokens", 600)),
            timeout_seconds=int(cfg.get("explain.api.timeout_seconds", 30)),
        )
    raise ValueError(
        f"explain.provider must be 'template' or 'api', got {kind!r}."
    )
