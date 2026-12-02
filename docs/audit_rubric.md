# Two-reviewer audit rubric

This rubric defines the columns in the audit sheet exported by
`python -m molgate.cli export-audit`. **The system never fills these columns.**
Two reviewers fill them independently, then
`python -m molgate.cli score-audit` computes agreement and support rates.

## How to run the audit

1. Export the sheet. It contains a stratified random sample of routed cases.
2. Copy it twice: `audit_reviewer_a.csv`, `audit_reviewer_b.csv`.
3. Each reviewer fills only the score columns, without seeing the other sheet.
4. Score both with `score-audit`, which reports Cohen's kappa per criterion,
   the citation-support rate and the unsupported-claim rate.

Reviewers see: the SMILES, the model's prediction and calibrated confidence,
the route, the rule-based evidence flag, the structural neighbor table, the
retrieved literature passages with identifiers, and the summary if one was
generated. Reviewers judge the **evidence**, not whether the prediction was
correct — the prediction is immutable and is not under review.

## Pre-filled columns (exported, do not edit)

| Column | Meaning |
|---|---|
| `case_id` | Stable identifier for the sampled case |
| `inchikey` | Standardized molecule identifier |
| `smiles` | Canonical SMILES |
| `prediction` | Model class, 0 or 1 (immutable) |
| `calibrated_probability` | Calibrated probability of class 1 |
| `reliability` | Selected reliability score |
| `route` | FAST or EVIDENCE |
| `evidence_flag` | SUPPORTS, CONFLICTS, MIXED or INSUFFICIENT |
| `n_structural_neighbors` | Neighbors returned |
| `n_literature_passages` | Passages returned (0 means no suitable source found) |
| `summary_provider` | `template`, `api`, or `none` |
| `data_source` | `tox21` or `fixture` — a fixture row is not a result |

## Score columns (reviewers fill these)

### 1. `assay_match` — 0, 1 or 2

Does the retrieved literature concern the **same assay or biological target**
as the endpoint under test?

- **0 — no match.** Unrelated target or unrelated assay.
- **1 — partial.** Related pathway or target family, different assay.
- **2 — match.** Same target and assay class.
- **NA** — no literature was returned.

### 2. `chemical_relevance` — 0, 1 or 2

Are the structural neighbors chemically relevant to the query molecule?

- **0 — not relevant.** High similarity score is an artifact; no shared
  pharmacophore or meaningful substructure.
- **1 — partially relevant.** Shares a fragment but differs where it matters.
- **2 — relevant.** Shares the scaffold or a toxicologically meaningful
  substructure.

### 3. `source_quality` — 0, 1 or 2

Quality of the retrieved sources as evidence.

- **0 — poor.** No identifier resolvable, or not a primary or review source.
- **1 — adequate.** Identifiable and legitimate, but indirect or low detail.
- **2 — good.** Primary study or authoritative review, identifier resolves.
- **NA** — no literature was returned.

### 4. `traceability` — 0, 1 or 2

Can **every factual statement** shown to the user be traced to a supplied
identifier?

- **0 — not traceable.** At least one factual claim has no identifier, or cites
  an identifier not in the supplied set.
- **1 — partially traceable.** Statements carry identifiers but at least one
  identifier does not actually support its claim.
- **2 — fully traceable.** Every factual statement carries an identifier that
  supports it.

Judge only factual statements. Restating the prediction, the confidence, the
route or the flag is not a factual literature claim.

### 5. `unsupported_claims` — integer >= 0

Count of factual sentences shown to the user that are not supported by any
supplied source. Enter `0` if there are none. If no summary was generated,
enter `0` and leave `traceability` as the structural-table judgement.

### 6. `flag_agreement` — `agree` or `disagree`

Does the rule-based `evidence_flag` match your own reading of the evidence?
This audits the flag rule, not the model.

### 7. `notes` — free text

Anything the numbers miss. Especially: a source that looks authoritative but is
not, or a neighbor whose similarity is misleading.

## Derived measures

- **Cohen's kappa** per ordinal criterion (`assay_match`,
  `chemical_relevance`, `source_quality`, `traceability`) and for
  `flag_agreement`. `NA` rows are excluded pairwise, and the excluded count is
  reported.
- **Citation-support rate** = fraction of audited cases with
  `traceability == 2`.
- **Unsupported-claim rate** = total `unsupported_claims` divided by the number
  of audited cases that had a generated summary.

Kappa on a small sample is unstable. Report the sample size and the number of
usable pairs alongside it.
