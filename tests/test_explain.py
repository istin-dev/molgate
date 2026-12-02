"""Providers, the validator, and running end to end with no API key."""

from __future__ import annotations

import pytest

from molgate.explain.provider import ApiProvider, SummaryPayload, make_provider
from molgate.explain.template import TemplateProvider
from molgate.explain.validator import (
    extract_citations,
    generate_validated_summary,
    validate_summary,
)
from molgate.retrieval.evidence_flag import (
    CONFLICTS,
    FLAGS,
    INSUFFICIENT,
    MIXED,
    SUPPORTS,
)


def make_payload(
    *,
    flag: str = SUPPORTS,
    with_literature: bool = True,
    with_structural: bool = True,
) -> SummaryPayload:
    return SummaryPayload(
        prediction=1,
        calibrated_probability=0.87,
        reliability=0.87,
        reliability_score_name="r1",
        route="EVIDENCE",
        evidence_flag=flag,
        flag_explanation="3 of 4 labelled neighbors agree with the predicted class 1",
        endpoint="NR-AhR",
        structural_neighbors=(
            [
                {
                    "inchikey": "KEY01-FIXTURE-N",
                    "mol_ids": "FIX0001",
                    "smiles": "c1ccccc1",
                    "tanimoto_similarity": 0.82,
                    "endpoint_label": 1.0,
                    "label_observed": True,
                    "scaffold_match": True,
                },
                {
                    "inchikey": "KEY02-FIXTURE-N",
                    "mol_ids": "FIX0002",
                    "smiles": "Cc1ccccc1",
                    "tanimoto_similarity": 0.61,
                    "endpoint_label": "not measured",
                    "label_observed": False,
                    "scaffold_match": False,
                },
            ]
            if with_structural
            else []
        ),
        literature_passages=(
            [
                {
                    "passage_id": "FIXP0001",
                    "title": "FIXTURE passage on AhR activation",
                    "doi_or_url": "fixture://not-a-real-doi/0001",
                    "year": 2001,
                    "score": 4.2,
                    "min_score_cutoff": 0.5,
                }
            ]
            if with_literature
            else []
        ),
        structural_message="" if with_structural else "no suitable source found",
        literature_message="" if with_literature else "no suitable source found",
        data_source="fixture",
    )


# --- the payload is the only channel into a provider ---------------------

def test_payload_is_frozen():
    payload = make_payload()
    with pytest.raises(Exception):
        payload.prediction = 0  # type: ignore[misc]


def test_allowed_identifiers_cover_both_channels():
    ids = make_payload().allowed_identifiers()
    assert "FIXP0001" in ids
    assert "KEY01-FIXTURE-N" in ids


def test_prompt_context_carries_no_labels_or_keys():
    context = make_payload().as_prompt_context()
    serialised = str(context).lower()
    assert "api_key" not in serialised
    assert "molgate_api_key" not in serialised
    # The payload exposes the prediction but never the ground-truth label.
    assert "ground_truth" not in serialised
    assert "label_true" not in serialised


# --- the template provider needs no model and no key --------------------

def test_template_provider_runs_without_any_key(monkeypatch):
    monkeypatch.delenv("MOLGATE_API_KEY", raising=False)
    provider = TemplateProvider()
    available, reason = provider.available()
    assert available is True
    assert reason == ""
    text = provider.generate(make_payload())
    assert text
    assert "FIXP0001" in text


@pytest.mark.parametrize("flag", list(FLAGS))
@pytest.mark.parametrize("with_literature", [True, False])
@pytest.mark.parametrize("with_structural", [True, False])
def test_template_output_always_passes_its_own_validator(
    flag, with_literature, with_structural
):
    """Regression: the fallback text must never be rejected by the validator.

    The template is the fallback of last resort, so if the validator rejects it
    there is nothing left to show. An earlier version failed this: the
    INSUFFICIENT wording "neither supports nor contradicts the prediction"
    tripped both the flag-name check and the conflict-claim check.
    """
    payload = make_payload(
        flag=flag, with_literature=with_literature, with_structural=with_structural
    )
    text = TemplateProvider().generate(payload)
    assert flag in text, f"{flag} must be restated verbatim"
    result = validate_summary(text, payload)
    assert result.valid, result.reasons


def test_flag_names_are_matched_as_tokens_not_substrings():
    """The English word "supports" is not a declaration of the SUPPORTS flag."""
    payload = make_payload(flag=INSUFFICIENT)
    text = (
        "The rule-based evidence flag is INSUFFICIENT, so the retrieved evidence "
        "neither supports nor contradicts the prediction [FIXP0001]."
    )
    result = validate_summary(text, payload)
    assert result.valid, result.reasons


def test_an_unhedged_claim_is_still_caught():
    """The negation guard must not become a loophole."""
    payload = make_payload(flag=INSUFFICIENT)
    text = (
        "The rule-based evidence flag is INSUFFICIENT. The retrieved passage "
        "supports the prediction [FIXP0001]."
    )
    result = validate_summary(text, payload)
    assert result.valid is False
    assert any("claims corroboration" in r for r in result.reasons)


def test_template_summary_is_deterministic():
    payload = make_payload()
    assert TemplateProvider().generate(payload) == TemplateProvider().generate(payload)


def test_template_says_no_suitable_source_when_nothing_was_found():
    payload = make_payload(with_literature=False, flag=INSUFFICIENT)
    text = TemplateProvider().generate(payload)
    assert "no suitable source found" in text
    assert validate_summary(text, payload).valid


def test_template_carries_the_assay_outcome_disclaimer():
    text = TemplateProvider().generate(make_payload())
    assert "in vitro assay outcomes" in text
    assert "not a clinical" in text


def test_template_reports_unlabelled_neighbors():
    text = TemplateProvider().generate(make_payload())
    assert "no measured label" in text


# --- the validator -------------------------------------------------------

def test_extract_citations_finds_bracketed_identifiers():
    assert extract_citations("A claim [FIXP0001]. Another [FIXP0002].") == [
        "FIXP0001",
        "FIXP0002",
    ]
    assert extract_citations("no citations here") == []
    # Repeats are de-duplicated but order is preserved.
    assert extract_citations("[B] [A] [B]") == ["B", "A"]


def test_validator_rejects_an_unsupported_citation():
    payload = make_payload()
    text = (
        "The rule-based evidence flag is SUPPORTS. A related study found "
        "activation [FIXP9999]."
    )
    result = validate_summary(text, payload)
    assert result.valid is False
    assert "FIXP9999" in result.unsupported_identifiers
    assert any("not in the supplied set" in r for r in result.reasons)


def test_validator_accepts_a_supplied_citation():
    payload = make_payload()
    text = (
        "The rule-based evidence flag is SUPPORTS. A retrieved passage reports "
        "AhR activation [FIXP0001]."
    )
    assert validate_summary(text, payload).valid is True


def test_validator_rejects_a_flag_contradiction():
    payload = make_payload(flag=CONFLICTS)
    text = (
        "The rule-based evidence flag is CONFLICTS, but overall the evidence "
        "supports the prediction [FIXP0001]."
    )
    result = validate_summary(text, payload)
    assert result.valid is False
    assert any("claims corroboration" in r for r in result.reasons)


def test_validator_rejects_naming_a_different_flag():
    payload = make_payload(flag=CONFLICTS)
    text = "The rule-based evidence flag is SUPPORTS [FIXP0001]."
    result = validate_summary(text, payload)
    assert result.valid is False
    assert any("but the rule-based flag is CONFLICTS" in r for r in result.reasons)


def test_validator_rejects_corroboration_claims_on_insufficient_evidence():
    payload = make_payload(flag=INSUFFICIENT)
    text = (
        "The rule-based evidence flag is INSUFFICIENT. The retrieved record "
        "corroborates the predicted class [FIXP0001]."
    )
    result = validate_summary(text, payload)
    assert result.valid is False
    assert any("claims corroboration" in r for r in result.reasons)


def test_validator_requires_the_flag_to_be_restated():
    payload = make_payload()
    text = "The molecule is predicted active [FIXP0001]."
    result = validate_summary(text, payload)
    assert result.valid is False
    assert any("does not restate" in r for r in result.reasons)
    # The requirement can be relaxed explicitly, but not silently.
    assert validate_summary(text, payload, require_flag_restated=False).valid is True


def test_validator_rejects_an_empty_summary():
    result = validate_summary("   ", make_payload())
    assert result.valid is False
    assert "empty" in result.reasons[0]


# --- fallback behaviour --------------------------------------------------

class _BadProvider:
    name = "api"

    def available(self):
        return True, ""

    def generate(self, payload):
        return "Evidence supports the prediction strongly [FIXP9999]."


class _CrashingProvider:
    name = "api"

    def available(self):
        return True, ""

    def generate(self, payload):
        raise RuntimeError("network exploded")


def test_invalid_generated_summary_falls_back_to_the_template():
    payload = make_payload(flag=CONFLICTS)
    out = generate_validated_summary(_BadProvider(), payload)
    assert out["provider_used"] == "template"
    assert out["provider_requested"] == "api"
    assert out["fell_back"] is True
    assert out["fallback_reasons"]
    assert out["validation"]["valid"] is True
    # The rejected text's own validation is kept for the record.
    assert out["rejected_text_validation"]["valid"] is False
    assert "FIXP9999" not in out["summary"]


def test_a_crashing_provider_falls_back_rather_than_failing():
    out = generate_validated_summary(_CrashingProvider(), make_payload())
    assert out["provider_used"] == "template"
    assert any("network exploded" in r for r in out["fallback_reasons"])


def test_template_provider_does_not_report_a_fallback():
    out = generate_validated_summary(TemplateProvider(), make_payload())
    assert out["provider_used"] == "template"
    assert out["fell_back"] is False
    assert out["fallback_reasons"] == []


# --- hard rule 6: no key, no problem; and never log the key -------------

def test_api_provider_is_unavailable_without_its_env_var(monkeypatch):
    monkeypatch.delenv("MOLGATE_API_KEY", raising=False)
    provider = ApiProvider(api_key_env="MOLGATE_API_KEY")
    available, reason = provider.available()
    assert available is False
    assert "is not set" in reason


def test_api_provider_describe_never_leaks_the_key(monkeypatch):
    monkeypatch.setenv("MOLGATE_API_KEY", "sk-super-secret-value")
    provider = ApiProvider(api_key_env="MOLGATE_API_KEY")
    described = provider.describe()
    serialised = str(described)
    assert "sk-super-secret-value" not in serialised
    assert described["api_key_present"] is True
    assert described["api_key_env"] == "MOLGATE_API_KEY"


def test_api_provider_raises_a_helpful_error_with_no_key(monkeypatch):
    monkeypatch.delenv("MOLGATE_API_KEY", raising=False)
    provider = ApiProvider(api_key_env="MOLGATE_API_KEY")
    with pytest.raises(RuntimeError, match="use explain.provider: template"):
        provider.generate(make_payload())


def test_system_runs_end_to_end_with_no_api_key(monkeypatch):
    monkeypatch.delenv("MOLGATE_API_KEY", raising=False)
    out = generate_validated_summary(
        ApiProvider(api_key_env="MOLGATE_API_KEY"), make_payload()
    )
    assert out["summary"], "a summary must still be produced without a key"
    assert out["provider_used"] == "template"
    assert out["fell_back"] is True


def test_make_provider_from_config(fixture_config):
    assert isinstance(make_provider(fixture_config), TemplateProvider)
    fixture_config.set("explain.provider", "api")
    assert isinstance(make_provider(fixture_config), ApiProvider)
    fixture_config.set("explain.provider", "magic")
    with pytest.raises(ValueError, match="must be 'template' or 'api'"):
        make_provider(fixture_config)


def test_no_api_key_appears_anywhere_in_the_config(default_config):
    """Hard rule 6: a key must never be written into a config file."""
    serialised = str(default_config.as_dict()).lower()
    for marker in ("sk-", "api_key:", "secret", "bearer "):
        assert marker not in serialised, f"{marker!r} must not appear in the config"
    # Only the NAME of the environment variable is stored.
    assert default_config.get("explain.api.api_key_env") == "MOLGATE_API_KEY"
