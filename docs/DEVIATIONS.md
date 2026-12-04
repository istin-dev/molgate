# Deviations and inferred design decisions

Per PROJECT_RULES.md, `docs/paper.tex` is the source of truth. Anything the code does
differently, and anything the code had to decide because the design did not
say, is recorded here.

## D-00 — paper.tex is a reconstruction, not the author's paper

**Status:** open, needs author action.

The author's `docs/paper.tex` was not present in the repository. The current
`docs/paper.tex` was written from `PROJECT_RULES.md` and the phase prompts as a
specification so the code had a single source of truth. It contains no results.

Every entry below marked **inferred** is a decision taken in that reconstruction
rather than one read from the author's design. When the real paper arrives, each
must be checked against it.

## D-01 — r1 and r2 induce identical rankings (inferred consequence)

For single-task binary classification, `r1 = max(p, 1-p)` and
`r2 = 1 - H_b(p)/log 2` are both strictly monotone increasing in `|p - 0.5|`.
They therefore produce the same ordering of molecules, the same risk-coverage
curve, and the same AURC. Selecting "the best of r1, r2, r3 by validation AURC"
is in practice a choice between r1/r2 (tied) and r3.

**What the code does:** all three are implemented as specified. Selection
compares AURC and breaks exact ties deterministically using
`reliability.tie_break_order` (default `[r1, r2, r3]`). The run record stores
every candidate's AURC plus a boolean `r1_r2_tied` so the tie is visible rather
than hidden.

**Implication for the write-up:** do not present r1-vs-r2 as an empirical
finding. Report the identity and compare r1/r2 against r3 only.

## D-02 — multi-seed aggregation varies initialisation, not the split

The brief asks to "aggregate over seeds (at least three)" and also to use a
deterministic scaffold split. These are in tension: a seeded deterministic
scaffold split is the same split for every seed.

**What the code does:** `run.eval_seeds` varies model initialisation and MC
dropout sampling only. The scaffold split is fixed by `split.seed` and is
identical across eval seeds. `metrics.json` records
`seed_variation: "model_init_only"`.

**Implication:** the reported spread is initialisation variance. It is not
split variance and must not be described as such. Varying the split instead
would require refitting temperature, tau and the fingerprint choice per split.

## D-03 — risk-target mode can be infeasible (inferred)

The design does not say what to do when no tau satisfies the Clopper-Pearson
bound (common when the validation positive count is small).

**What the code does:** records `tau: "unavailable"` with reason
`risk_target_infeasible`, then falls back to `gate.infeasible_fallback`
(default `budget`) and records `mode_used` alongside the requested mode.

## D-04 — duplicate label conflict policy (inferred)

The design says to group by InChIKey before splitting but not how to reconcile
disagreeing labels within a group.

**What the code does:** majority vote, with ties resolved to **missing** (never
to a guessed class). Configurable via `standardize.duplicate_label_policy`;
the alternative `drop` makes any conflicting group missing. Counts of grouped
and conflicting records are reported.

## D-05 — evidence flag requires an observed neighbor label (inferred)

Equation (eq:flag) defines `q` as the agreeing fraction among neighbors with
similarity >= s_min. A neighbor whose label for this endpoint is missing cannot
agree or disagree.

**What the code does:** the qualifying set `N_s` requires similarity >= s_min
**and** an observed label. Neighbors with missing labels are returned to the
user for transparency but excluded from `m` and `q`. This follows hard rule 3
(missing is never treated as negative). The counts of similar-but-unlabelled
neighbors are reported in the evidence payload.

## D-06 — ECE is computed on confidence, with 15 equal-width bins (inferred)

The brief requires a documented bin count but not the binning scheme.

**What the code does:** 15 equal-width bins over `max(p, 1-p)` in [0.5, 1.0],
top-label (confidence) ECE. Empty bins are skipped and the number of populated
bins is recorded. The bin count is `eval.ece_bins`.

## D-07 — multitask path is kept open but not exercised

`data.endpoints` accepts a list for multitask training, and the loss and
metrics are written to handle a label matrix with a mask. Only the
single-endpoint path (`data.endpoint`) is tested. Multitask is **not run**.

## D-08 — latency is not measured on fixture runs

Latency per path is meaningless at fixture scale (about 30 molecules) and
would be mistakable for a result.

**What the code does:** on runs where `data_source` is `fixture`, latency
fields are written as `"not run"` with reason `fixture_run`. They are measured
only when `data_source` is `tox21`.

## D-09 — BM25 minimum-score cutoff is scale-dependent

BM25 scores are not normalised, so `retrieval.literature.min_score` has no
transferable default. The shipped value (1.0) is a placeholder.

**What the code does:** the raw score and the cutoff are both recorded with
every literature result so the cutoff's effect is auditable. The README states
the value must be tuned on validation queries against the operator's own
corpus before any real run.

## D-11 — GCN cannot consume edge features

The design asks for "identical featurization, readout and training budget"
across GCN, GIN and GAT. The featurization, readout and budget are identical.
The convolutions are not equal in what they can read: `GCNConv` has no
edge-feature path, while GIN (as `GINEConv`) and GAT (via `edge_dim`) both
consume the encoded bond features.

**What the code does:** `models/gnn.py` records `uses_edge_features` per
backbone in the run record, so a GCN-versus-GIN comparison is never read as
architecture-only. A GCN result is a result for "GCN without edge features".

## D-12 — the fixture smoke run uses a random split

`configs/fixture.yaml` sets `split.method: random`, while
`configs/default.yaml` uses `scaffold` as the design requires.

**Why:** the 35 synthetic fixture molecules fall into a handful of
Bemis-Murcko scaffold groups, mostly one large benzene group. A scaffold split
over them leaves the validation split one-class, which short-circuits
temperature scaling, the reliability-score choice and the risk-target
threshold — exactly the paths the smoke run exists to exercise.

**What this does not change:** scaffold splitting is still the real protocol
and is tested directly in `tests/test_split.py` (determinism, disjointness,
grouping). No fixture run is a result in any case.

## D-13 — budget-mode quantile corrected (the brief's formula was inverted)

**This is a correction to the specification, not an implementation choice.**

The brief defines budget mode as

    tau = the (1 - rho_target) quantile of validation reliability scores

and describes `rho_target` as a *retrieval budget*. Those two statements
contradict each other. Routing is `FAST if r >= tau`, so the molecules sent to
retrieval are exactly those with `r < tau`, and their fraction is the quantile
level itself. With `rho_target = 0.3`, the brief's formula gives
`tau = Q_0.9...` sorry, `Q_0.7`, which routes **70%** of molecules, not 30%.
The formula makes `rho_target` the *coverage*, the opposite of its name.

**What the code does:** `tau = Q_{rho_target}(r)`, so `rho_target` is the
retrieval rate its name promises. Verified by
`tests/test_gate.py::test_budget_mode_targets_the_requested_retrieval_rate`,
which asserts the achieved validation retrieval rate matches `rho_target`.

`docs/paper.tex` eq. (tau-budget) has been written with the corrected form.
**If the author's own paper contains the `(1 - rho_target)` form, that equation
needs fixing there too** — or `rho_target` renamed to a coverage target.

## D-10 — Tanimoto on MACCS keys

MACCS is a fixed 167-bit key set; Tanimoto over it behaves differently from
Tanimoto over hashed circular fingerprints, and it is in the candidate set only
because the brief lists it. Selection is by validation neighbor-label AUROC, so
no claim is made about cross-fingerprint similarity comparability.
