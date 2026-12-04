# Project rules

## Project
Confidence-aware retrieval-augmented molecular property prediction with graph neural networks (final-year research prototype, Python).

A GNN predicts Tox21 assay outcomes. A calibrated reliability score gates retrieval of structural neighbors and literature records. Retrieval never changes the prediction.

Tox21 labels are assay outcomes, not clinical or general safety labels. Say so in the README, CLI output, and demo. This is a research-screening prototype, not a clinical, toxicological, or regulatory tool.

## Source of truth
The design is in `docs/paper.tex` (framework and evaluation protocol). Implement that design. If the code must differ, record what and why in `docs/DEVIATIONS.md` instead of silently changing it.

## Hard rules (apply to every task)
1. **No fabricated results.** Never invent, estimate, or reuse numbers as Tox21 results. Fixture and smoke-test runs are tagged `data_source: fixture` in `metrics.json`, and every report, CLI output, and table must print "FIXTURE, not Tox21 results" for them. Anything not run is reported as "not run".
2. **No test leakage.** Test data is used only in the final `evaluate` step. Preprocessing statistics, class weights, temperature scaling, reliability-score choice, gate threshold, fingerprint choice, and retrieval parameters are fit on train and validation only.
3. **Missing labels are masked** in the loss and in per-endpoint metrics. Never treat missing as negative.
4. **The GNN prediction is immutable.** Retrieved neighbors, literature, and generated text are stored and shown separately and never relabel or overwrite the model output. A test must assert this.
5. **No fabricated sources.** Evidence comes only from the structural index (training molecules) and the local literature corpus, always with identifiers. If nothing suitable is found, return "no suitable source found".
6. **Language model is optional.** The system must run end to end without an API key. Keys come from environment variables only and are never written to source, logs, configs, reports, or run outputs.
7. **No data or model files in git.** `data/`, `outputs/`, and model checkpoints are gitignored. Document where to put local data.
8. **Honest reporting.** When you finish a task, list the commands you ran, which passed or failed, and which output file each number came from. State remaining limitations.

## Stack defaults (keep configurable, avoid heavy extras)
- Python 3.10 or 3.11; PyTorch; PyTorch Geometric; RDKit; scikit-learn; XGBoost; NumPy; pandas; PyYAML; pytest.
- Structural retrieval uses RDKit fingerprints with `BulkTanimotoSimilarity` (no vector database needed at Tox21 scale).
- Literature retrieval uses BM25 (`rank_bm25`) or scikit-learn TF-IDF as a fallback. Dense embeddings are optional and off by default.
- CPU is enough for Tox21. Support GPU if available. Streamlit is an optional extra for the demo only.
- Add a dependency only when needed, and say why in the README.

## Repository layout
```
configs/default.yaml        all settings: endpoint, split, model, uncertainty, gate, retrieval, optional LLM
data/                       gitignored: raw/, processed/, literature/
docs/                       paper.tex, DEVIATIONS.md, audit_rubric.md
src/molgate/
  data/        loading.py, standardize.py, split.py
  features/    fingerprints.py, graphs.py
  models/      baselines.py, gnn.py
  uncertainty/ mc_dropout.py, ensemble.py, calibration.py, reliability.py
  gate/        threshold.py, routing.py, metrics.py
  retrieval/   structural.py, literature.py, evidence_flag.py
  explain/     provider.py, validator.py, template.py
  eval/        metrics.py, bootstrap.py, audit.py, report.py
  cli.py
tests/ (with fixtures/)     tiny hand-made fixture, labeled as fixture
scripts/make_paper_tables.py  metrics.json -> LaTeX tables (refuses fixture runs)
outputs/                    gitignored: runs/<run_id>/
```

## Commands (keep the README in sync)
```
python -m molgate.cli prepare-data --config configs/default.yaml
python -m molgate.cli train-baselines --config configs/default.yaml
python -m molgate.cli train-gnn --config configs/default.yaml
python -m molgate.cli calibrate --config configs/default.yaml
python -m molgate.cli route --config configs/default.yaml
python -m molgate.cli evaluate --config configs/default.yaml
python -m molgate.cli predict --smiles "CCO" --config configs/default.yaml
pytest -q
```

## Run records
Every run writes `outputs/runs/<run_id>/` with: `config.yaml` (snapshot), `versions.json` (Python, torch, PyG, RDKit, scikit-learn, XGBoost, git commit), `metrics.json` (includes `data_source`, endpoint, dataset version, split seed, calibration method, gate threshold and its selection mode, retrieval settings), `predictions.csv`, `routing.csv`. If a metric cannot be computed (for example AUC on a one-class split), write `unavailable` with the reason.

## Conventions
- Fixed seeds everywhere; deterministic splits.
- Type hints, small functions, useful error messages (invalid SMILES are counted and reported, never silently dropped).
- Defaults you choose (hyperparameters, `s_min`, `m`, `q_hi`, `q_lo`, `top_k`) are documented in the config and README as placeholders to be tuned on validation data, not as results.
- Output always labels sections: MODEL OUTPUT, ROUTE, RETRIEVED STRUCTURAL EVIDENCE, RETRIEVED LITERATURE, GENERATED SUMMARY (optional).

## Working style
- Start each task in plan mode: inspect the repo, summarize what exists, write a short plan, then implement without stopping at the plan.
- Preserve existing working code. Make small, coherent steps and run tests as you go.
- Ask me only when a real blocker prevents safe or meaningful progress; otherwise pick a documented default.
- Commit at the end of each phase with a clear message.
