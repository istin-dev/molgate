# molgate — confidence-aware retrieval-augmented molecular property prediction

A graph neural network predicts a **Tox21 assay outcome**. A calibrated
reliability score decides whether supporting evidence is retrieved for human
review. **Retrieval never changes the prediction.**

> **Tox21 labels are in vitro assay outcomes, not clinical or general safety
> labels.** This is a research-screening prototype, not a clinical,
> toxicological, or regulatory tool. See
> [Limitations and responsible use](#limitations-and-responsible-use).

> **No results are reported here.** No experiment has been run on real Tox21
> data in this repository. Everything verified so far ran on a tiny synthetic
> fixture and is tagged `data_source: fixture`. The paper-table script refuses
> fixture runs.

## What it does

1. **Predict.** A GNN (GCN, GIN or GAT) outputs a probability for one assay
   endpoint. Temperature scaling, fitted on validation only, calibrates it.
2. **Score reliability.** `r1` (calibrated max-probability), `r2` (1 − binary
   entropy) or `r3` (1 − mutual information), chosen on validation by lowest
   area under the risk–coverage curve.
3. **Gate.** `FAST` if reliability ≥ τ, otherwise `EVIDENCE`. τ is selected on
   validation, either to a retrieval budget or to a Clopper–Pearson risk target.
4. **Retrieve.** Structural neighbours from a **training-only** fingerprint
   index, plus passages from a **local** literature corpus. Both carry
   identifiers; if nothing suitable is found, the answer is
   `"no suitable source found"`.
5. **Flag and explain.** A rule-based flag (`SUPPORTS` / `CONFLICTS` / `MIXED` /
   `INSUFFICIENT`) summarises neighbour agreement. An optional, validated
   summary restates the flag and cites a `passage_id` on every factual sentence.

The prediction from step 1 is **immutable**: steps 4 and 5 are stored in
separate fields and are asserted not to touch it.

### What this design cannot do

Because retrieval cannot change the prediction, this system **cannot improve
ROC-AUC or PR-AUC** over its own backbone. The contribution is selective
prediction quality and evidence provenance. Any write-up must say so.

## Install

Python 3.10 or 3.11. CPU is enough.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -e .                # core
pip install -e ".[dev]"         # + pytest
pip install -e ".[demo]"        # + Streamlit (optional demo only)
```

If PyTorch needs a specific build, install it first from
<https://pytorch.org/get-started/locally/>; a CPU wheel is fine.

### Dependencies and why each is here

| Package | Why |
|---|---|
| `torch`, `torch_geometric` | the GNN and its graph batching |
| `rdkit` | SMILES parsing, standardization, fingerprints, Bemis–Murcko scaffolds |
| `scikit-learn` | Random Forest baseline, metrics, TF-IDF fallback |
| `xgboost` | the second fingerprint baseline |
| `numpy`, `pandas` | arrays and tabular run outputs |
| `pyyaml` | the config file |
| `rank_bm25` | literature retrieval (TF-IDF is the fallback if absent) |
| `scipy` | the Clopper–Pearson bound; already present via scikit-learn |
| `pytest` | tests (dev extra) |
| `streamlit` | the optional demo only (demo extra) |

No vector database: `BulkTanimotoSimilarity` is fast enough at Tox21 scale.
Dense embeddings are not used and are off by default.

## Data preparation

`data/` is gitignored. Put files there yourself.

### Tox21 CSV → `data/raw/tox21.csv`

Download the MoleculeNet Tox21 CSV (`tox21.csv.gz`, from
<https://moleculenet.org/datasets-1> or the DeepChem mirror) and place it at
the path in `data.raw_csv`. Expected schema:

| Column | Meaning |
|---|---|
| `smiles` | compound SMILES |
| `mol_id` | MoleculeNet identifier, e.g. `TOX3021` |
| 12 assay columns | `1` active, `0` inactive, **empty = not measured** |

An empty cell means *not measured*. It is **never** read as inactive.

Then set `data.dataset_version` in the config to something traceable, e.g.
`"tox21-moleculenet-2017"`.

### Literature corpus → `data/literature/corpus.jsonl`

You collect this yourself. Nothing is downloaded and nothing is invented.
JSONL (one object per line) or CSV, with these fields:

| Field | Type | Notes |
|---|---|---|
| `passage_id` | str | unique; this is what a summary cites |
| `title` | str | source title |
| `doi_or_url` | str | a resolvable identifier; an empty value is reported, not hidden |
| `year` | int or `""` | |
| `text` | str | the indexed passage; must not be empty |

```json
{"passage_id": "P0001", "title": "…", "doi_or_url": "10.1000/xyz", "year": 2015, "text": "…"}
```

Optional synonyms at `data/literature/synonyms.json`, keyed by InChIKey:

```json
{"LFQSCWFLJHTTHZ-UHFFFAOYSA-N": ["ethanol", "ethyl alcohol"]}
```

Queries are built from the assay description, task keywords and these
synonyms. **The raw SMILES is never the only query term.**

## Running the pipeline

```bash
python -m molgate.cli prepare-data     --config configs/default.yaml
python -m molgate.cli train-baselines  --config configs/default.yaml
python -m molgate.cli train-gnn        --config configs/default.yaml
python -m molgate.cli calibrate        --config configs/default.yaml
python -m molgate.cli route            --config configs/default.yaml
python -m molgate.cli evaluate         --config configs/default.yaml
python -m molgate.cli predict --smiles "CCO" --config configs/default.yaml
pytest -q
```

Run them in that order; each stage names the command to run first if something
it needs is missing.

To exercise everything on the synthetic fixture instead, swap the config:

```bash
python -m molgate.cli prepare-data --config configs/fixture.yaml
# … same sequence …
```

### Audit

```bash
python -m molgate.cli export-audit --config configs/default.yaml
# copy the sheet twice, two reviewers fill it independently
python -m molgate.cli score-audit --sheet-a a.csv --sheet-b b.csv --config configs/default.yaml
```

The export leaves every rubric column **empty**. The system never fills them.
See [docs/audit_rubric.md](docs/audit_rubric.md).

### Paper tables

```bash
python scripts/make_paper_tables.py outputs/runs/evaluate-<timestamp> --out docs/tables.tex
```

It **refuses** any run tagged `data_source: fixture` and exits with status 3.

### Demo

```bash
streamlit run scripts/demo.py -- --config configs/default.yaml   # needs the demo extra
python scripts/demo.py --config configs/default.yaml --smiles "CCO"   # terminal
```

## Output contract

`predict`, the demo and the reports all use the same labelled sections, so a
reader can always tell model output from retrieved context from generated text:

```
MODEL OUTPUT                     the GNN's prediction, calibrated probability, reliability
ROUTE                            FAST or EVIDENCE, with the reason and tau
RETRIEVED STRUCTURAL EVIDENCE    training-index neighbours + the rule-based flag
RETRIEVED LITERATURE             local-corpus passages with identifiers
GENERATED SUMMARY (optional)     generated text, clearly marked, or "not run"
```

## Run records

Every stage writes `outputs/runs/<run_id>/` (gitignored):

| File | Contents |
|---|---|
| `config.yaml` | the full config as used |
| `versions.json` | Python, torch, PyG, RDKit, scikit-learn, XGBoost, git commit |
| `metrics.json` | `data_source`, endpoint, dataset version, split seed, calibration method, τ and its mode, retrieval settings, metrics, limitations |
| `predictions.csv` | per-molecule prediction, probability, reliability, route |
| `routing.csv` | the route, its reason, τ, model and config version |
| `evidence.csv` | retrieved evidence per molecule, in its own columns |

Fitted state passes between stages through `outputs/state/`, and **each
artifact records the split it was fitted on**, so checking for leakage is a
file read rather than a code audit.

A metric that cannot be computed is written as
`{"value": "unavailable", "reason": …}` — never as `0`, never omitted. Anything
not attempted is `"not run"`.

## Configuration reference

All settings live in [configs/default.yaml](configs/default.yaml).
**Every numeric value there is an untuned placeholder, not a result.**

| Key | Meaning |
|---|---|
| `data.endpoint` | the assay endpoint to model (`data.endpoints` accepts a list for multitask, not yet exercised) |
| `data.raw_csv`, `data.dataset_version` | where your CSV is, and how to cite it |
| `standardize.*` | sanitize, largest fragment, canonical SMILES, InChIKey, duplicate policy |
| `split.method`, `split.fractions`, `split.seed` | `scaffold` (default) or `random`, 80/10/10, seeded |
| `fingerprints.baseline` | Morgan/ECFP radius and bits for the baselines |
| `fingerprints.retrieval_candidates` | candidate set for the retrieval fingerprint, chosen on validation |
| `gnn.*` | backbone, width, depth, dropout, readout, optimiser, early stopping |
| `uncertainty.method` | `mc_dropout` (with `passes`) or `ensemble` (with `members`) |
| `calibration.method` | `temperature` or `none`; fitted on validation only |
| `reliability.candidates`, `reliability.tie_break_order` | which scores to consider, and how to break ties |
| `gate.mode` | `budget` (uses `rho_target`) or `risk_target` (uses `alpha`) |
| `gate.rho_target` | **target retrieval rate** — the fraction routed to evidence |
| `gate.alpha`, `gate.confidence_level` | risk target and the Clopper–Pearson level |
| `gate.infeasible_fallback` | what to do when no τ meets `alpha` |
| `retrieval.structural.top_k`, `s_min`, `m`, `q_hi`, `q_lo` | neighbours returned and the evidence-flag rule |
| `retrieval.literature.*` | corpus path, retriever, `top_k`, `min_score`, assay descriptions |
| `explain.provider` | `template` (no model, no key) or `api` |
| `explain.api.api_key_env` | the **name** of the environment variable holding the key |
| `eval.ece_bins`, `eval.bootstrap.*`, `eval.audit.*` | binning, resampling, audit sampling |

### Parameters you must tune before any real run

Tune these on **validation data only**, then record what you chose:

`gnn.hidden_dim`, `gnn.num_layers`, `gnn.dropout`, `gnn.lr`,
`uncertainty.mc_dropout.passes`, `gate.rho_target` or `gate.alpha`,
`retrieval.structural.s_min`, `m`, `q_hi`, `q_lo`, `top_k`, and
`retrieval.literature.min_score`.

`retrieval.literature.min_score` especially: BM25 scores are not normalised, so
the shipped `1.0` is meaningless for your corpus.

### The language model is optional

The system runs end to end with **no API key**. The default provider is a
deterministic template that uses no model and no network. If you enable the API
provider, the key is read **only** from the environment variable named in
`explain.api.api_key_env`:

```bash
export MOLGATE_API_KEY="…"        # never commit this
```

Keys are never written to source, logs, configs, reports or run outputs, and a
test provokes a leak to prove it.

## Design and deviations

- [docs/paper.tex](docs/paper.tex) — the framework and evaluation protocol.
  **This file is a reconstruction** written from the project brief because the
  author's own paper was not in the repository. Replace it with the real paper
  and re-check the implementation.
- [docs/DEVIATIONS.md](docs/DEVIATIONS.md) — every place the code differs from
  that design, or had to decide something the design did not state. Read
  **D-01** (r1 and r2 rank identically), **D-02** (seeds vary initialisation,
  not the split) and **D-13** (the budget-mode quantile in the brief was
  inverted) before writing up any results.
- [docs/audit_rubric.md](docs/audit_rubric.md) — the two-reviewer rubric.

## Tests

```bash
pytest -q
```

Covering, among other things: masking (a missing label must change the loss),
split disjointness and determinism, invalid-SMILES counting, duplicate
grouping, one-class metric handling, ECE on a hand-computed case, bootstrap
reproducibility, MC-dropout variation with normalization layers held in eval,
temperature fitted on validation only, reliability scores in [0, 1], routing
determinism, **retrieval leaving the stored prediction identical**,
query-excluded-from-index, oracle and random reference policies, evidence-flag
cases, validator rejection of unsupported citations and flag contradictions,
running end to end with no API key, and the table script refusing fixture runs.

## Limitations and responsible use

- **Tox21 labels are in vitro assay outcomes.** They are not clinical
  endpoints, not human safety determinations and not regulatory
  classifications. A prediction here is a research-screening signal only.
- **Retrieval cannot improve accuracy.** The prediction is immutable by design.
- **No real results exist yet** in this repository. Fixture runs are tagged and
  the table script refuses them.
- **Statistical power is limited.** One endpoint under a scaffold split leaves
  few positives in test, so intervals on routing metrics are wide and policy
  comparisons are descriptive, not significance claims.
- **Multi-seed spread is initialisation variance**, not split variance
  (DEVIATIONS D-02).
- **The literature channel is only as good as your corpus** and inherits its
  coverage and bias.
- **Scaffold splits approximate but do not reproduce** prospective
  distribution shift.
- **Generated summaries are generated text.** They are constrained and
  validated, and displayed separately for that reason.
- **The evidence flag is advisory.** It never relabels a prediction, and
  `INSUFFICIENT` is a common and honest outcome at low similarity.

## Repository layout

```
configs/        default.yaml (real runs), fixture.yaml (smoke runs)
data/           gitignored: raw/, processed/, literature/
docs/           paper.tex, ieee_paper.tex, DEVIATIONS.md, audit_rubric.md
docs/reports/   generated PDFs (see below)
scripts/        make_paper_tables.py, demo.py
scripts/reports/ PDF generators for docs/reports/
src/molgate/    data/ features/ models/ uncertainty/ gate/ retrieval/ explain/ eval/ cli.py
tests/          tests + fixtures/ (synthetic, labelled FIXTURE)
outputs/        gitignored: runs/<run_id>/, state/, checkpoints/
```

## Documents

| File | What it is |
|---|---|
| `docs/paper.tex` | Design specification and evaluation protocol. **A reconstruction**, not an author's paper — see DEVIATIONS D-00. Contains no results. |
| `docs/ieee_paper.tex` | IEEEtran conference manuscript. Compile with `pdflatex` twice, or open in Overleaf. **Contains no results**; its Table II is a reporting template whose every cell reads "not run". |
| `docs/DEVIATIONS.md` | D-00 … D-13: every point where the code departs from the specification, and why. |
| `docs/audit_rubric.md` | The blinded two-reviewer rubric for the human audit. |
| `docs/reports/build-report.pdf` | Build and verification report: commands run, what passed, open decisions. |
| `docs/reports/developer-handbook.pdf` | Code map, the hard-rule → enforcement → test table, and ten ready-to-use prompts for continuing the work. |
| `docs/reports/ieee-paper-preview.pdf` | Two-column preview rendered from `docs/ieee_paper.tex`. Convenience only — the `.tex` is the submission artifact. |

### Regenerating the PDFs

The generators need two extra packages that are **not** project dependencies,
because nothing in `src/molgate/` imports them:

```bash
pip install reportlab pypdf
python scripts/reports/make_report.py
python scripts/reports/make_handbook.py
python scripts/reports/render_ieee_preview.py
```
