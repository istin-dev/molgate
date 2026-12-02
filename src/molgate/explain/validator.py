"""Summary validation.

A summary is REJECTED when it:
  * cites an identifier that is not in the supplied set (a fabricated source,
    hard rule 5); or
  * contradicts the rule-based evidence flag -- for instance claiming support
    while the flag is CONFLICTS or INSUFFICIENT (hard rule 4's spirit: the
    rule-based verdict is not overridden by generated text).

On rejection the caller falls back to the template summary. The rejection
reason is recorded so the fallback is visible in the run record rather than
silent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..retrieval.evidence_flag import CONFLICTS, FLAGS, INSUFFICIENT, MIXED, SUPPORTS
from .provider import SummaryPayload

#: Bracketed identifiers, e.g. [P0003] or [ABCDEFGHIJKLMN-UHFFFAOYSA-N].
CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.:\-/]*)\]")

#: Phrases that assert corroboration. Checked only against incompatible flags.
_SUPPORT_CLAIMS = (
    "evidence supports",
    "supports the prediction",
    "corroborat",
    "consistent with the retrieved",
    "confirms the prediction",
    "confirmed by the retrieved",
    "in agreement with the retrieved",
    "the literature confirms",
)
_CONFLICT_CLAIMS = (
    "evidence conflicts",
    "contradicts the prediction",
    "disagrees with the prediction",
)

#: Words that negate a following claim phrase, e.g. "neither supports the
#: prediction nor ...". Without this, a correct hedge reads as a claim.
_NEGATORS = (
    "neither",
    "does not",
    "do not",
    "did not",
    "cannot",
    "can not",
    "not ",
    "no ",
    "never",
    "without",
    "fails to",
    "nor",
)

#: How far back to look for a negator before a claim phrase.
_NEGATION_WINDOW = 40

#: Which flags each kind of claim is incompatible with.
_SUPPORT_INCOMPATIBLE = {CONFLICTS, INSUFFICIENT, MIXED}
_CONFLICT_INCOMPATIBLE = {SUPPORTS, INSUFFICIENT}


@dataclass
class ValidationResult:
    """Whether a summary may be shown, and if not, why not."""

    valid: bool
    reasons: list[str] = field(default_factory=list)
    cited_identifiers: list[str] = field(default_factory=list)
    unsupported_identifiers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reasons": list(self.reasons),
            "cited_identifiers": list(self.cited_identifiers),
            "unsupported_identifiers": list(self.unsupported_identifiers),
        }


def _is_negated(lowered: str, position: int) -> bool:
    """Whether a negator appears just before `position`.

    A hedge such as "neither supports nor contradicts the prediction" must not
    be read as a corroboration claim.
    """
    window = lowered[max(0, position - _NEGATION_WINDOW) : position]
    return any(neg in window for neg in _NEGATORS)


def _unnegated_claims(lowered: str, phrases: tuple[str, ...]) -> list[str]:
    """Claim phrases that appear without a preceding negator."""
    hits: list[str] = []
    for phrase in phrases:
        start = 0
        while True:
            idx = lowered.find(phrase, start)
            if idx == -1:
                break
            if not _is_negated(lowered, idx):
                hits.append(phrase)
                break
            start = idx + len(phrase)
    return hits


def _declares_flag(text: str, flag: str) -> bool:
    """Whether the text names a flag as a flag.

    Flag names are matched case-sensitively on word boundaries, because the
    flags are uppercase tokens and the provider instructions require restating
    them verbatim. Without this, the ordinary English word "supports" inside a
    sentence would read as a declaration of the SUPPORTS flag.
    """
    return re.search(rf"\b{re.escape(flag)}\b", text) is not None


def extract_citations(text: str) -> list[str]:
    """Bracketed identifiers in order of first appearance."""
    out: list[str] = []
    seen: set[str] = set()
    for match in CITATION_RE.finditer(text or ""):
        ident = match.group(1)
        if ident not in seen:
            seen.add(ident)
            out.append(ident)
    return out


def validate_summary(
    text: str, payload: SummaryPayload, *, require_flag_restated: bool = True
) -> ValidationResult:
    """Check a summary against the supplied identifiers and the rule-based flag."""
    result = ValidationResult(valid=True)

    if not (text or "").strip():
        result.valid = False
        result.reasons.append("the summary is empty")
        return result

    lowered = text.lower()

    # 1. No fabricated identifiers.
    allowed = payload.allowed_identifiers()
    cited = extract_citations(text)
    result.cited_identifiers = cited
    unsupported = [c for c in cited if c not in allowed]
    if unsupported:
        result.valid = False
        result.unsupported_identifiers = unsupported
        result.reasons.append(
            f"cites identifier(s) not in the supplied set: {unsupported}. "
            f"Supplied: {sorted(allowed) if allowed else 'none'}"
        )

    # 2. The flag must be restated, and must not be contradicted.
    flag = payload.evidence_flag
    if flag in FLAGS:
        if require_flag_restated and not _declares_flag(text, flag):
            result.valid = False
            result.reasons.append(
                f"does not restate the rule-based evidence flag {flag}"
            )

        other_flags = [f for f in FLAGS if f != flag and _declares_flag(text, f)]
        if other_flags:
            result.valid = False
            result.reasons.append(
                f"states evidence flag(s) {other_flags} but the rule-based flag "
                f"is {flag}"
            )

        if flag in _SUPPORT_INCOMPATIBLE:
            hits = _unnegated_claims(lowered, _SUPPORT_CLAIMS)
            if hits:
                result.valid = False
                result.reasons.append(
                    f"claims corroboration ({hits}) while the rule-based flag is {flag}"
                )
        if flag in _CONFLICT_INCOMPATIBLE:
            hits = _unnegated_claims(lowered, _CONFLICT_CLAIMS)
            if hits:
                result.valid = False
                result.reasons.append(
                    f"claims a conflict ({hits}) while the rule-based flag is {flag}"
                )

    # 3. An empty literature channel must not be papered over.
    if not payload.literature_passages:
        literature_ids = {
            str(p.get("passage_id"))
            for p in payload.literature_passages
            if p.get("passage_id")
        }
        structural_ids = {
            str(n.get("inchikey"))
            for n in payload.structural_neighbors
            if n.get("inchikey")
        }
        invented = [c for c in cited if c not in literature_ids | structural_ids]
        if invented and invented not in ([],):
            # Already reported above as unsupported; keep the reason specific.
            if not unsupported:
                result.valid = False
                result.reasons.append(
                    "cites a literature identifier although no passage was retrieved"
                )

    return result


def generate_validated_summary(
    provider: Any, payload: SummaryPayload, *, require_flag_restated: bool = True
) -> dict[str, Any]:
    """Generate, validate, and fall back to the template on any failure.

    The returned dict always carries which provider actually produced the text
    and why a fallback happened, so a reader can tell generated text from the
    deterministic template.
    """
    from .template import TemplateProvider

    attempted = getattr(provider, "name", "unknown")
    fallback_reasons: list[str] = []
    text = ""
    validation: ValidationResult | None = None

    ok, why = provider.available()
    if not ok:
        fallback_reasons.append(f"{attempted} provider unavailable: {why}")
    else:
        try:
            text = provider.generate(payload)
        except Exception as exc:  # noqa: BLE001 - never crash a prediction
            fallback_reasons.append(
                f"{attempted} provider raised {type(exc).__name__}: {exc}"
            )
        else:
            validation = validate_summary(
                text, payload, require_flag_restated=require_flag_restated
            )
            if validation.valid:
                return {
                    "summary": text,
                    "provider_used": attempted,
                    "provider_requested": attempted,
                    "validation": validation.as_dict(),
                    "fell_back": False,
                    "fallback_reasons": [],
                }
            fallback_reasons.append(
                "generated summary failed validation: "
                + "; ".join(validation.reasons)
            )

    template_text = TemplateProvider().generate(payload)
    template_validation = validate_summary(
        template_text, payload, require_flag_restated=require_flag_restated
    )
    return {
        "summary": template_text,
        "provider_used": "template",
        "provider_requested": attempted,
        "validation": template_validation.as_dict(),
        "rejected_text_validation": validation.as_dict() if validation else None,
        "fell_back": attempted != "template",
        "fallback_reasons": fallback_reasons,
    }
