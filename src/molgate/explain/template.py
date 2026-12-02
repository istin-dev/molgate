"""The default summary provider: a deterministic template, no model, no key.

Everything it writes is derived from the payload it was given, so it is
trivially traceable: every literature sentence carries its passage_id, and the
evidence flag is restated verbatim. It is also the fallback whenever the
optional API provider is unavailable or its output fails validation.
"""

from __future__ import annotations

from .. import DISCLAIMER
from ..retrieval.evidence_flag import CONFLICTS, INSUFFICIENT, MIXED, SUPPORTS
from ..retrieval.literature import NO_SOURCE
from .provider import SummaryPayload, SummaryProvider

_FLAG_SENTENCE = {
    SUPPORTS: (
        "The rule-based evidence flag is SUPPORTS: the labelled structural "
        "neighbors above the similarity cutoff mostly agree with the predicted "
        "class."
    ),
    CONFLICTS: (
        "The rule-based evidence flag is CONFLICTS: the labelled structural "
        "neighbors above the similarity cutoff mostly disagree with the "
        "predicted class, so treat this prediction with particular caution."
    ),
    MIXED: (
        "The rule-based evidence flag is MIXED: the labelled structural "
        "neighbors above the similarity cutoff neither clearly agree nor "
        "clearly disagree with the predicted class."
    ),
    INSUFFICIENT: (
        "The rule-based evidence flag is INSUFFICIENT: there were too few "
        "labelled structural neighbors above the similarity cutoff to judge "
        "agreement, so the retrieved evidence neither supports nor contradicts "
        "the prediction."
    ),
}


class TemplateProvider(SummaryProvider):
    """Deterministic, citation-complete summary. No network, no key."""

    name = "template"
    requires_key = False

    def generate(self, payload: SummaryPayload) -> str:
        lines: list[str] = []

        # 1. Model output, restated without interpretation.
        label = "active" if payload.prediction == 1 else "inactive"
        lines.append(
            f"The model predicts {label} (class {payload.prediction}) for assay "
            f"endpoint {payload.endpoint}, with calibrated probability "
            f"{payload.calibrated_probability:.3f} and reliability "
            f"{payload.reliability:.3f} ({payload.reliability_score_name})."
        )

        # 2. Route.
        if payload.route == "EVIDENCE":
            lines.append(
                "The confidence gate routed this molecule to the evidence path, "
                "so supporting records were retrieved for review."
            )
        else:
            lines.append(
                "The confidence gate routed this molecule to the fast path; any "
                "evidence shown below was retrieved for inspection only."
            )

        # 3. The flag, restated verbatim.
        lines.append(
            _FLAG_SENTENCE.get(
                payload.evidence_flag,
                f"The rule-based evidence flag is {payload.evidence_flag}.",
            )
        )

        # 4. Structural evidence, each neighbor identified.
        if payload.structural_neighbors:
            labelled = [
                n for n in payload.structural_neighbors if n.get("label_observed")
            ]
            top = payload.structural_neighbors[0]
            lines.append(
                f"The closest training neighbor is {top['inchikey']} at Tanimoto "
                f"similarity {top['tanimoto_similarity']} with endpoint label "
                f"{top['endpoint_label']} [{top['inchikey']}]."
            )
            if len(labelled) != len(payload.structural_neighbors):
                lines.append(
                    f"{len(payload.structural_neighbors) - len(labelled)} of the "
                    f"{len(payload.structural_neighbors)} retrieved neighbors have "
                    f"no measured label for this endpoint and were excluded from "
                    f"the agreement calculation."
                )
        else:
            lines.append(
                f"No structural neighbors were returned from the training index: "
                f"{payload.structural_message or NO_SOURCE}."
            )

        # 5. Literature evidence, each sentence cited.
        if payload.literature_passages:
            for p in payload.literature_passages:
                title = p.get("title") or "untitled passage"
                year = p.get("year", "unknown")
                lines.append(
                    f"A retrieved local-corpus passage is titled \"{title}\" "
                    f"({year}, {p.get('doi_or_url', 'no identifier in corpus')}) "
                    f"[{p['passage_id']}]."
                )
        else:
            lines.append(
                f"{NO_SOURCE} in the local literature corpus"
                + (
                    f": {payload.literature_message}"
                    if payload.literature_message
                    and payload.literature_message != NO_SOURCE
                    else ""
                )
                + "."
            )

        # 6. Scope limit, always.
        lines.append(DISCLAIMER)

        return " ".join(lines)
