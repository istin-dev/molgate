"""Human-readable reporting.

Every report carries `data_source`, and a fixture run prints
"FIXTURE, not Tox21 results" at the top and bottom (hard rule 1).

Output is always divided into the labelled sections required by PROJECT_RULES.md:
MODEL OUTPUT, ROUTE, RETRIEVED STRUCTURAL EVIDENCE, RETRIEVED LITERATURE,
GENERATED SUMMARY (optional). The labels exist so a reader can always tell
model output from retrieved context from generated text.
"""

from __future__ import annotations

from typing import Any

from .. import DISCLAIMER, FIXTURE_WARNING
from ..retrieval.literature import NO_SOURCE

SECTIONS = (
    "MODEL OUTPUT",
    "ROUTE",
    "RETRIEVED STRUCTURAL EVIDENCE",
    "RETRIEVED LITERATURE",
    "GENERATED SUMMARY",
)
_RULE = "-" * 72


def _fmt(value: Any, digits: int = 4) -> str:
    """Render a metric, an `unavailable` dict, or a `not run` dict."""
    if isinstance(value, dict):
        if "value" in value:
            inner = value["value"]
            reason = value.get("reason")
            if isinstance(inner, (int, float)):
                text = f"{float(inner):.{digits}f}"
            else:
                text = str(inner)
            return f"{text}" + (f" ({reason})" if reason else "")
        return str(value)
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    if value is None:
        return "not run"
    return str(value)


def banner(data_source: str) -> list[str]:
    lines = [_RULE, f"data_source: {data_source}"]
    if data_source == "fixture":
        lines.append(f"*** {FIXTURE_WARNING} ***")
    lines.append(_RULE)
    return lines


def footer(data_source: str) -> list[str]:
    lines = [_RULE]
    if data_source == "fixture":
        lines.append(f"*** {FIXTURE_WARNING} ***")
    lines.append(DISCLAIMER)
    lines.append(_RULE)
    return lines


def render_prediction(payload: dict[str, Any]) -> str:
    """The `predict` output, with every section labelled."""
    data_source = str(payload.get("data_source", "fixture"))
    out: list[str] = banner(data_source)

    out.append(f"SMILES (input):      {payload.get('input_smiles', '')}")
    out.append(f"SMILES (standardized): {payload.get('smiles', '')}")
    out.append(f"InChIKey:            {payload.get('inchikey', '')}")
    out.append(f"Endpoint:            {payload.get('endpoint', '')}")
    out.append("")

    # --- MODEL OUTPUT ---
    model = payload.get("model_output", {}) or {}
    out.append("MODEL OUTPUT")
    out.append(f"  prediction (class):      {_fmt(model.get('prediction'), 0)}")
    out.append(f"  predicted label:         {model.get('predicted_label', 'not run')}")
    out.append(f"  calibrated probability:  {_fmt(model.get('calibrated_probability'))}")
    out.append(
        f"  reliability ({model.get('reliability_score', 'n/a')}):"
        f"{' ' * max(1, 12 - len(str(model.get('reliability_score', 'n/a'))))}"
        f"{_fmt(model.get('reliability'))}"
    )
    out.append(f"  calibration temperature: {_fmt(model.get('temperature'))}")
    out.append(
        "  note: this value is model output and is never altered by retrieval "
        "or generated text"
    )
    out.append("")

    # --- ROUTE ---
    route = payload.get("route", {}) or {}
    out.append("ROUTE")
    out.append(f"  route:          {route.get('route', 'not run')}")
    out.append(f"  reason:         {route.get('reason', 'not run')}")
    out.append(f"  tau:            {_fmt(route.get('tau'))}")
    out.append(f"  threshold mode: {route.get('threshold_mode', 'not run')}")
    out.append("")

    # --- RETRIEVED STRUCTURAL EVIDENCE ---
    structural = payload.get("structural_evidence", {}) or {}
    out.append("RETRIEVED STRUCTURAL EVIDENCE")
    flag = payload.get("evidence_flag", {}) or {}
    out.append(f"  evidence flag:  {flag.get('flag', 'not run')} (advisory only)")
    if flag.get("explanation"):
        out.append(f"  basis:          {flag['explanation']}")
    neighbors = structural.get("neighbors", []) or []
    if neighbors:
        out.append(
            f"  index: {structural.get('index_size', 0)} training molecules "
            f"({structural.get('fingerprint', {}).get('description', '')})"
        )
        out.append(
            "  "
            + f"{'InChIKey':<30}{'Tanimoto':>10}{'Label':>14}{'Scaffold':>10}"
        )
        for n in neighbors:
            out.append(
                "  "
                + f"{str(n.get('inchikey', ''))[:29]:<30}"
                + f"{float(n.get('tanimoto_similarity', 0)):>10.4f}"
                + f"{str(n.get('endpoint_label', '')):>14}"
                + f"{'match' if n.get('scaffold_match') else '-':>10}"
            )
    else:
        out.append(f"  {structural.get('message') or NO_SOURCE}")
    out.append("")

    # --- RETRIEVED LITERATURE ---
    literature = payload.get("literature_evidence", {}) or {}
    out.append("RETRIEVED LITERATURE")
    passages = literature.get("passages", []) or []
    if passages:
        out.append(
            f"  retriever: {literature.get('retriever', 'none')}, corpus size "
            f"{literature.get('corpus_size', 0)}, cutoff "
            f"{literature.get('min_score_cutoff', 0)}"
        )
        for p in passages:
            out.append(f"  [{p.get('passage_id')}] {p.get('title', '')}")
            out.append(
                f"      {p.get('doi_or_url', 'no identifier in corpus')} "
                f"({p.get('year', 'unknown')}), score {_fmt(p.get('score'))}"
            )
    else:
        out.append(f"  {literature.get('message') or NO_SOURCE}")
    out.append("")

    # --- GENERATED SUMMARY (optional) ---
    summary = payload.get("generated_summary")
    out.append("GENERATED SUMMARY (optional)")
    if summary:
        out.append(
            f"  provider used: {summary.get('provider_used')} "
            f"(requested: {summary.get('provider_requested')})"
        )
        if summary.get("fell_back"):
            out.append(
                f"  fell back to the template because: "
                f"{'; '.join(summary.get('fallback_reasons', []))}"
            )
        out.append("  --- generated text begins ---")
        for line in _wrap(str(summary.get("summary", "")), 68):
            out.append(f"  {line}")
        out.append("  --- generated text ends ---")
    else:
        out.append("  not run (no summary was requested)")

    out.extend([""] + footer(data_source))
    return "\n".join(out)


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > width and current:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines or [""]


def render_evaluation(metrics: dict[str, Any]) -> str:
    """The `evaluate` summary, printed from metrics.json."""
    data_source = str(metrics.get("data_source", "fixture"))
    out: list[str] = banner(data_source)
    out.append(f"run_id:           {metrics.get('run_id', '')}")
    out.append(f"endpoint:         {metrics.get('endpoint', '')}")
    out.append(f"dataset version:  {metrics.get('dataset_version', 'unset')}")
    out.append(f"split:            {metrics.get('split_method')} seed={metrics.get('split_seed')}")
    out.append(f"calibration:      {metrics.get('calibration_method')}")
    out.append(
        f"gate threshold:   {_fmt(metrics.get('gate_threshold'))} "
        f"(mode {metrics.get('gate_threshold_mode')})"
    )
    out.append("")

    test = metrics.get("test_metrics", {}) or {}
    if test:
        out.append("TEST-SPLIT PREDICTIVE METRICS (scored once, in evaluate)")
        out.append(f"  molecules scored:  {test.get('n_scored', 'not run')}")
        out.append(f"  excluded (missing label): {test.get('n_excluded_missing', 'not run')}")
        out.append(f"  ROC-AUC:           {_fmt(test.get('roc_auc'))}")
        out.append(f"  PR-AUC:            {_fmt(test.get('pr_auc'))}")
        out.append(f"  Brier:             {_fmt(test.get('brier'))}")
        ece = test.get("ece", {})
        out.append(
            f"  ECE:               {_fmt(ece)} "
            f"({ece.get('n_bins', '?')} bins, "
            f"{ece.get('n_populated_bins', '?')} populated)"
            if isinstance(ece, dict)
            else f"  ECE:               {_fmt(ece)}"
        )
        out.append("")

    policies = metrics.get("routing_policies", {}) or {}
    if policies:
        out.append("ROUTING POLICIES")
        header = (
            f"  {'policy':<14}{'retr.rate':>11}{'sel.risk':>11}"
            f"{'err.capture':>13}{'enrichment':>12}"
        )
        out.append(header)
        for name in ("no_retrieval", "random", "gate", "always_on", "oracle"):
            p = policies.get(name)
            if not p:
                continue
            out.append(
                f"  {name:<14}"
                + f"{_stat(p, 'retrieval_rate'):>11}"
                + f"{_stat(p, 'fast_path_selective_risk'):>11}"
                + f"{_stat(p, 'error_capture'):>13}"
                + f"{_stat(p, 'error_enrichment'):>12}"
            )
        out.append("")

    latency = metrics.get("latency", {}) or {}
    if latency:
        out.append("LATENCY PER PATH")
        for key, value in latency.items():
            out.append(f"  {key}: {_fmt(value)}")
        out.append("")

    limitations = metrics.get("limitations", []) or []
    if limitations:
        out.append("LIMITATIONS")
        for item in limitations:
            for line in _wrap(f"- {item}", 70):
                out.append(f"  {line}")
        out.append("")

    out.extend(footer(data_source))
    return "\n".join(out)


def _stat(policy: dict[str, Any], key: str) -> str:
    """Render one policy metric, handling the random policy's mean/sd form."""
    value = policy.get(key)
    if value is None:
        return "n/a"
    if isinstance(value, dict):
        if "mean" in value:
            return f"{value['mean']:.3f}"
        if "value" in value:
            inner = str(value["value"])
            # Abbreviate rather than truncate mid-word; the full reason is in
            # metrics.json.
            return {"unavailable": "unavail.", "not run": "not run"}.get(inner, inner[:9])
    if isinstance(value, (int, float)):
        return f"{float(value):.3f}"
    return str(value)[:9]
