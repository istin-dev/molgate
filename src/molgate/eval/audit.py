"""Two-reviewer audit: sheet export and agreement scoring.

The export writes a stratified random sample of routed cases with EMPTY score
columns. The system never fills them (docs/audit_rubric.md).

The scorer reads two filled sheets and computes Cohen's kappa per criterion
plus the citation-support and unsupported-claim rates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Columns the reviewers fill. Exported empty.
SCORE_COLUMNS = (
    "assay_match",
    "chemical_relevance",
    "source_quality",
    "traceability",
    "unsupported_claims",
    "flag_agreement",
    "notes",
)
ORDINAL_CRITERIA = (
    "assay_match",
    "chemical_relevance",
    "source_quality",
    "traceability",
)
PREFILLED_COLUMNS = (
    "case_id",
    "inchikey",
    "smiles",
    "prediction",
    "calibrated_probability",
    "reliability",
    "route",
    "evidence_flag",
    "n_structural_neighbors",
    "n_literature_passages",
    "summary_provider",
    "data_source",
)


def stratified_sample(
    frame: pd.DataFrame,
    *,
    sample_size: int,
    stratify_by: list[str],
    seed: int,
) -> pd.DataFrame:
    """Stratified random sample, allocating proportionally with a seeded RNG.

    Strata smaller than their allocation contribute everything they have; the
    shortfall is redistributed over the remaining rows so the requested size is
    met where possible.
    """
    if sample_size < 1:
        raise ValueError(f"eval.audit.sample_size must be >= 1, got {sample_size}.")
    missing = [c for c in stratify_by if c not in frame.columns]
    if missing:
        raise ValueError(
            f"Cannot stratify by {missing}: column(s) not present. "
            f"Available: {list(frame.columns)}."
        )
    if frame.empty:
        return frame.head(0).copy()

    rng = np.random.default_rng(seed)
    n_total = len(frame)
    take = min(sample_size, n_total)

    if not stratify_by:
        idx = rng.choice(n_total, size=take, replace=False)
        return frame.iloc[np.sort(idx)].reset_index(drop=True)

    groups = list(frame.groupby(stratify_by, sort=True, dropna=False))
    chosen: list[int] = []
    # Proportional allocation, then top up from the largest remaining strata.
    for _, group in groups:
        alloc = int(np.floor(take * len(group) / n_total))
        alloc = min(alloc, len(group))
        if alloc > 0:
            picks = rng.choice(group.index.to_numpy(), size=alloc, replace=False)
            chosen.extend(int(i) for i in picks)

    remaining = take - len(chosen)
    if remaining > 0:
        pool = np.array(sorted(set(frame.index.to_numpy().tolist()) - set(chosen)))
        if pool.size:
            picks = rng.choice(pool, size=min(remaining, pool.size), replace=False)
            chosen.extend(int(i) for i in picks)

    return frame.loc[sorted(chosen)].reset_index(drop=True)


def export_audit_sheet(
    cases: pd.DataFrame,
    out_path: str | Path,
    *,
    sample_size: int,
    stratify_by: list[str],
    seed: int,
    data_source: str,
) -> tuple[Path, dict[str, Any]]:
    """Write the audit sheet with EMPTY score columns."""
    sample = stratified_sample(
        cases, sample_size=sample_size, stratify_by=stratify_by, seed=seed
    )
    sheet = sample.copy()
    if "case_id" not in sheet.columns:
        sheet.insert(0, "case_id", [f"case{i:04d}" for i in range(len(sheet))])
    sheet["data_source"] = data_source
    for col in SCORE_COLUMNS:
        sheet[col] = ""  # reviewers fill these; the system never does

    ordered = [c for c in PREFILLED_COLUMNS if c in sheet.columns]
    ordered += [c for c in sheet.columns if c not in ordered]
    sheet = sheet[ordered]

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(path, index=False)

    report = {
        "path": str(path),
        "n_exported": int(len(sheet)),
        "requested_sample_size": sample_size,
        "stratify_by": list(stratify_by),
        "seed": seed,
        "data_source": data_source,
        "score_columns": list(SCORE_COLUMNS),
        "note": (
            "score columns are intentionally empty; two reviewers fill them "
            "independently (docs/audit_rubric.md)"
        ),
    }
    if data_source == "fixture":
        report["fixture_warning"] = "FIXTURE, not Tox21 results"
    return path, report


def cohens_kappa(a: list[Any], b: list[Any]) -> dict[str, Any]:
    """Cohen's kappa for two raters over paired, non-missing ratings."""
    pairs = [
        (str(x).strip(), str(y).strip())
        for x, y in zip(a, b)
        if str(x).strip() not in ("", "nan", "NA", "None")
        and str(y).strip() not in ("", "nan", "NA", "None")
    ]
    n_excluded = len(list(a)) - len(pairs)
    if not pairs:
        return {
            "value": "unavailable",
            "reason": "no usable rating pairs (all blank or NA)",
            "n_pairs": 0,
            "n_excluded": n_excluded,
        }

    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    categories = sorted(set(x) | set(y))
    n = len(pairs)

    observed = sum(1 for i in range(n) if x[i] == y[i]) / n
    expected = sum(
        (x.count(c) / n) * (y.count(c) / n) for c in categories
    )
    if abs(1.0 - expected) < 1e-12:
        return {
            "value": "unavailable",
            "reason": (
                "expected agreement is 1.0 (both reviewers used a single "
                "category); kappa is undefined"
            ),
            "observed_agreement": observed,
            "n_pairs": n,
            "n_excluded": n_excluded,
        }
    kappa = (observed - expected) / (1.0 - expected)
    return {
        "value": float(kappa),
        "observed_agreement": float(observed),
        "expected_agreement": float(expected),
        "n_pairs": n,
        "n_excluded": n_excluded,
        "categories": categories,
        "note": "kappa on a small sample is unstable; read it with n_pairs",
    }


def score_audit(
    sheet_a: str | Path, sheet_b: str | Path
) -> dict[str, Any]:
    """Cohen's kappa per criterion plus support rates, from two filled sheets."""
    a = pd.read_csv(sheet_a)
    b = pd.read_csv(sheet_b)

    if "case_id" not in a.columns or "case_id" not in b.columns:
        raise ValueError(
            "Both sheets must keep the exported `case_id` column so ratings can "
            "be paired."
        )
    merged = a.merge(b, on="case_id", suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError(
            "The two sheets share no case_id values; they are not two copies of "
            "the same exported sample."
        )

    out: dict[str, Any] = {
        "n_cases_in_a": int(len(a)),
        "n_cases_in_b": int(len(b)),
        "n_paired_cases": int(len(merged)),
        "kappa": {},
    }

    for col in (*ORDINAL_CRITERIA, "flag_agreement"):
        ca, cb = f"{col}_a", f"{col}_b"
        if ca not in merged.columns or cb not in merged.columns:
            out["kappa"][col] = {
                "value": "unavailable",
                "reason": f"column {col} is absent from one or both sheets",
            }
            continue
        out["kappa"][col] = cohens_kappa(
            merged[ca].tolist(), merged[cb].tolist()
        )

    # Citation-support rate: traceability == 2, per reviewer.
    out["citation_support_rate"] = {}
    for suffix, name in (("_a", "reviewer_a"), ("_b", "reviewer_b")):
        col = f"traceability{suffix}"
        if col not in merged.columns:
            out["citation_support_rate"][name] = {
                "value": "unavailable",
                "reason": "traceability column absent",
            }
            continue
        vals = pd.to_numeric(merged[col], errors="coerce")
        usable = vals.notna()
        out["citation_support_rate"][name] = (
            {
                "value": float((vals[usable] == 2).mean()),
                "n_usable": int(usable.sum()),
                "n_blank_or_na": int((~usable).sum()),
            }
            if usable.any()
            else {"value": "unavailable", "reason": "no usable traceability ratings"}
        )

    # Unsupported-claim rate: total claims / cases that had a generated summary.
    out["unsupported_claim_rate"] = {}
    had_summary = None
    if "summary_provider_a" in merged.columns:
        had_summary = merged["summary_provider_a"].astype(str).str.lower() != "none"
    for suffix, name in (("_a", "reviewer_a"), ("_b", "reviewer_b")):
        col = f"unsupported_claims{suffix}"
        if col not in merged.columns:
            out["unsupported_claim_rate"][name] = {
                "value": "unavailable",
                "reason": "unsupported_claims column absent",
            }
            continue
        vals = pd.to_numeric(merged[col], errors="coerce")
        usable = vals.notna()
        denom_mask = usable if had_summary is None else (usable & had_summary)
        denom = int(denom_mask.sum())
        out["unsupported_claim_rate"][name] = (
            {
                "value": float(vals[denom_mask].sum() / denom),
                "total_unsupported_claims": int(vals[denom_mask].sum()),
                "n_cases_with_summary": denom,
                "n_blank_or_na": int((~usable).sum()),
            }
            if denom
            else {
                "value": "unavailable",
                "reason": "no audited case had a generated summary with a rating",
            }
        )

    if "data_source_a" in merged.columns:
        sources = sorted(set(merged["data_source_a"].astype(str)))
        out["data_source"] = sources[0] if len(sources) == 1 else sources
        if "fixture" in sources:
            out["fixture_warning"] = "FIXTURE, not Tox21 results"

    return out
