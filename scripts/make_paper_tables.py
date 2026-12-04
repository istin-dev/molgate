"""metrics.json -> LaTeX tables.

REFUSES any run whose `data_source` is `fixture` (PROJECT_RULES.md hard rule 1).
A fixture number must never reach the paper, so the refusal is the point of
this script as much as the formatting is.

Usage
-----
    python scripts/make_paper_tables.py outputs/runs/evaluate-20250101-120000
    python scripts/make_paper_tables.py <run_dir> --out docs/tables.tex

A metric recorded as `unavailable` or `not run` is printed as such, never as a
number and never as a blank cell.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


class FixtureRunRefused(RuntimeError):
    """Raised when asked to tabulate a fixture run."""


def load_metrics(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir)
    if path.is_dir():
        path = path / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"No metrics.json found at {path}.")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def assert_real_run(metrics: dict[str, Any], source: str = "") -> None:
    """Refuse fixture runs and runs with no data_source at all."""
    data_source = metrics.get("data_source")
    where = f" ({source})" if source else ""
    if data_source is None:
        raise FixtureRunRefused(
            f"metrics.json{where} has no `data_source` field. Every run record "
            f"must declare one; refusing to tabulate it."
        )
    if data_source == "fixture":
        raise FixtureRunRefused(
            f"Refusing to build paper tables from a FIXTURE run{where}.\n"
            f"This run is tagged `data_source: fixture`, so its numbers are "
            f"synthetic and are not Tox21 results. Run the pipeline on real "
            f"Tox21 data and tabulate that run instead."
        )
    if data_source != "tox21":
        raise FixtureRunRefused(
            f"Unexpected data_source {data_source!r}{where}; expected 'tox21'. "
            f"Refusing to tabulate."
        )


def fmt(value: Any, digits: int = 3) -> str:
    """LaTeX cell for a metric, an `unavailable` dict, or a missing value."""
    if value is None:
        return r"\textit{not run}"
    if isinstance(value, dict):
        if "value" in value:
            inner = value["value"]
            if isinstance(inner, (int, float)):
                return f"{float(inner):.{digits}f}"
            return rf"\textit{{{_escape(str(inner))}}}"
        if "mean" in value:
            mean = float(value["mean"])
            sd = value.get("sd")
            if sd is None:
                return f"{mean:.{digits}f}"
            return f"{mean:.{digits}f} $\\pm$ {float(sd):.{digits}f}"
        return r"\textit{not run}"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return _escape(str(value))


def fmt_ci(record: Any, digits: int = 3) -> str:
    """Point estimate with its bootstrap interval, if there is one.

    The record may instead be a plain metric or an `unavailable` dict, which
    happens when no bootstrap was run; those are rendered as themselves rather
    than as "not run".
    """
    if not isinstance(record, dict):
        return fmt(record, digits)
    if "point_estimate" not in record:
        return fmt(record, digits)
    point = fmt(record.get("point_estimate"), digits)
    ci = record.get("ci")
    if not isinstance(ci, dict) or "lower" not in ci:
        return point
    return f"{point} [{float(ci['lower']):.{digits}f}, {float(ci['upper']):.{digits}f}]"


def _escape(text: str) -> str:
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
        ("$", r"\$"),
    ):
        text = text.replace(a, b)
    return text


def table_predictive(metrics: dict[str, Any]) -> str:
    test = metrics.get("test_metrics", {}) or {}
    boot = metrics.get("bootstrap", {}) or {}
    endpoint = _escape(str(metrics.get("endpoint", "")))
    n_scored = test.get("n_scored", "?")
    n_excluded = test.get("n_excluded_missing", "?")

    lines = [
        r"\begin{table}[t]",
        rf"\caption{{Test-split predictive and calibration metrics for endpoint "
        rf"\texttt{{{endpoint}}}. Values are point estimates with 95\% bootstrap "
        rf"intervals over test molecules. {n_scored} molecules scored; "
        rf"{n_excluded} excluded for a missing label.}}",
        r"\label{tab:predictive}",
        r"\centering",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Metric & Value [95\% CI] \\",
        r"\midrule",
        rf"ROC-AUC & {fmt_ci(boot.get('roc_auc', test.get('roc_auc')))} \\",
        rf"PR-AUC & {fmt_ci(boot.get('pr_auc', test.get('pr_auc')))} \\",
        rf"Brier & {fmt_ci(boot.get('brier', test.get('brier')))} \\",
        rf"ECE & {fmt_ci(boot.get('ece', test.get('ece')))} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def table_seeds(metrics: dict[str, Any]) -> str:
    agg = metrics.get("seed_aggregates", {}) or {}
    seeds = metrics.get("eval_seeds", []) or []
    lines = [
        r"\begin{table}[t]",
        rf"\caption{{Aggregation over {len(seeds)} seeds. These seeds vary model "
        rf"initialisation only; the scaffold split is identical across them, so "
        rf"the reported spread is initialisation variance.}}",
        r"\label{tab:seeds}",
        r"\centering",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Metric & Mean $\pm$ SD & Seeds \\",
        r"\midrule",
    ]
    for name, label in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("brier", "Brier")):
        record = agg.get(name, {})
        n = record.get("n_seeds", "--") if isinstance(record, dict) else "--"
        lines.append(rf"{label} & {fmt(record)} & {n} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_routing(metrics: dict[str, Any]) -> str:
    policies = metrics.get("routing_policies", {}) or {}
    tau = metrics.get("gate_threshold")
    mode = _escape(str(metrics.get("gate_threshold_mode", "")))

    lines = [
        r"\begin{table}[t]",
        rf"\caption{{Routing policies. The gate threshold $\tau = {fmt(tau, 4)}$ was "
        rf"selected on validation data in \texttt{{{mode}}} mode. Oracle routing "
        rf"requires ground truth and is an upper bound, not a deployable policy; "
        rf"random routing is matched to the gate's retrieval rate.}}",
        r"\label{tab:routing}",
        r"\centering",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Policy & Retr.\ rate & Sel.\ risk & Err.\ capture & Enrichment \\",
        r"\midrule",
    ]
    for key, label in (
        ("no_retrieval", "No retrieval"),
        ("random", "Random"),
        ("gate", r"Gate (ours)"),
        ("always_on", "Always-on"),
        ("oracle", "Oracle"),
    ):
        p = policies.get(key)
        if not isinstance(p, dict):
            lines.append(rf"{label} & \textit{{not run}} & \textit{{not run}} & \textit{{not run}} & \textit{{not run}} \\")
            continue
        lines.append(
            rf"{label} & {fmt(p.get('retrieval_rate'))} & "
            rf"{fmt(p.get('fast_path_selective_risk'))} & "
            rf"{fmt(p.get('error_capture'))} & "
            rf"{fmt(p.get('error_enrichment'))} \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def table_provenance(metrics: dict[str, Any]) -> str:
    rows = [
        ("Endpoint", metrics.get("endpoint")),
        ("Dataset version", metrics.get("dataset_version")),
        ("Split", f"{metrics.get('split_method')} (seed {metrics.get('split_seed')})"),
        ("Calibration", metrics.get("calibration_method")),
        ("Temperature", metrics.get("calibration_temperature")),
        ("Reliability score", metrics.get("reliability_score")),
        ("Gate mode", metrics.get("gate_threshold_mode")),
        ("Retrieval fingerprint", metrics.get("retrieval_fingerprint")),
        ("ECE bins", (metrics.get("test_metrics", {}) or {}).get("ece", {}).get("n_bins")),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\caption{Run provenance. Every fitted quantity was determined on train "
        r"and validation data only; the test split was scored once.}",
        r"\label{tab:provenance}",
        r"\centering",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Setting & Value \\",
        r"\midrule",
    ]
    for label, value in rows:
        rendered = fmt(value, 4) if isinstance(value, (int, float)) else _escape(str(value))
        lines.append(rf"{label} & {rendered} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def build_tables(metrics: dict[str, Any], source: str = "") -> str:
    assert_real_run(metrics, source)
    header = [
        "% Generated by scripts/make_paper_tables.py -- do not edit by hand.",
        f"% run_id: {metrics.get('run_id')}",
        f"% data_source: {metrics.get('data_source')}",
        f"% created: {metrics.get('created_utc')}",
        "",
    ]
    return "\n".join(
        header
        + [
            table_predictive(metrics),
            "",
            table_seeds(metrics),
            "",
            table_routing(metrics),
            "",
            table_provenance(metrics),
            "",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a real-run metrics.json into LaTeX tables. Refuses runs "
            "tagged data_source: fixture."
        )
    )
    parser.add_argument("run_dir", help="an evaluate run directory, or a metrics.json")
    parser.add_argument("--out", default=None, help="write the tables here")
    args = parser.parse_args(argv)

    try:
        metrics = load_metrics(args.run_dir)
        tables = build_tables(metrics, source=str(args.run_dir))
    except FixtureRunRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tables, encoding="utf-8")
        print(f"tables written to {path}")
    else:
        print(tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
