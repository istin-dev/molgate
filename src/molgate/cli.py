"""molgate command line interface.

Stages, in order:

  prepare-data     raw CSV -> standardized, deduplicated dataset + scaffold split
  train-baselines  RF and XGBoost on fingerprints (train fit, validation score)
  train-gnn        GNN training with early stopping on validation ROC-AUC
  calibrate        temperature + reliability-score choice, VALIDATION ONLY
  route            tau selection + routing, VALIDATION-fitted tau
  evaluate         the one and only time the test split is scored
  predict          one SMILES -> labelled sections
  export-audit     stratified audit sheet with EMPTY score columns
  score-audit      two filled sheets -> Cohen's kappa and support rates

Hard rule 2 is structural here: only `evaluate` reads the test split, and
every fitted artifact records the split it came from.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import DISCLAIMER, FIXTURE_WARNING
from .config import Config
from .runrecord import RunRecord, detect_data_source, not_run
from . import pipeline as pl


# --------------------------------------------------------------------------
# prepare-data
# --------------------------------------------------------------------------

def cmd_prepare_data(cfg: Config, args: argparse.Namespace) -> int:
    from .data.loading import class_balance, prepare_dataset, pos_weights, write_processed
    from .data.split import make_split, write_split

    record = RunRecord("prepare-data", cfg)
    record.snapshot()
    print(record.banner())

    dataset = prepare_dataset(cfg)
    print(dataset.standardization)

    processed_path = write_processed(dataset, cfg)
    split = make_split(dataset.frame, cfg)
    split_path = write_split(split, cfg)

    from .data.split import attach_split, subset

    merged = attach_split(dataset.frame, split.assignments)
    train = subset(merged, "train")

    # Class balance and weights from TRAIN ONLY (hard rule 2).
    balance = class_balance(train, dataset.endpoints)
    weights = pos_weights(
        train, dataset.endpoints, enabled=bool(cfg.get("class_weights.use_pos_weight", True))
    )

    record.update_metrics(
        {
            "dataset": dataset.summary(),
            "split": split.summary(),
            "class_balance_train_only": balance,
            "pos_weight_train_only": weights,
            "processed_dataset_path": str(processed_path),
            "split_assignments_path": str(split_path),
            "limitations": pl.limitations_for(cfg),
        }
    )
    metrics_path = record.write_metrics()

    pl.write_state(
        cfg,
        "prepare.json",
        {
            "fitted_on": "train (class balance and weights) / all (standardization)",
            "endpoints": dataset.endpoints,
            "pos_weight_train_only": weights,
            "class_balance_train_only": balance,
            "processed_dataset_path": str(processed_path),
            "split_assignments_path": str(split_path),
            "data_source": record.data_source,
        },
    )

    print(f"\nprocessed dataset: {processed_path}")
    print(f"split assignments: {split_path}")
    print(f"metrics:           {metrics_path}")
    print(json.dumps(split.summary(), indent=2))
    for ep in dataset.endpoints:
        print(f"\nclass balance (TRAIN ONLY) for {ep}: {balance[ep]}")
        print(f"pos_weight (TRAIN ONLY) for {ep}: {weights[ep]}")
    if record.data_source == "fixture":
        print(f"\n*** {FIXTURE_WARNING} ***")
    return 0


# --------------------------------------------------------------------------
# train-baselines
# --------------------------------------------------------------------------

def cmd_train_baselines(cfg: Config, args: argparse.Namespace) -> int:
    from .models.baselines import result_summary, train_baselines

    record = RunRecord("train-baselines", cfg)
    record.snapshot()
    print(record.banner())

    frames = pl.load_splits(cfg)
    state = pl.read_state(cfg, "prepare.json", "prepare-data")
    pos_weight = (state.get("pos_weight_train_only") or {}).get(frames.endpoint)

    results = train_baselines(
        frames.train,
        frames.val,
        frames.endpoint,
        cfg,
        pos_weight=pos_weight,
        seed=int(cfg.get("run.seed")),
    )
    summary = result_summary(results)

    record.update_metrics(
        {
            "splits": frames.summary(),
            "baselines": summary,
            "test_metrics": not_run("the test split is scored only in evaluate"),
            "limitations": pl.limitations_for(cfg),
        }
    )
    metrics_path = record.write_metrics()

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nmetrics: {metrics_path}")
    if record.data_source == "fixture":
        print(f"*** {FIXTURE_WARNING} ***")
    return 0


# --------------------------------------------------------------------------
# train-gnn
# --------------------------------------------------------------------------

def cmd_train_gnn(cfg: Config, args: argparse.Namespace) -> int:
    from .models.gnn import train_gnn
    from .uncertainty.ensemble import train_ensemble

    record = RunRecord("train-gnn", cfg)
    record.snapshot()
    print(record.banner())

    frames = pl.load_splits(cfg)
    state = pl.read_state(cfg, "prepare.json", "prepare-data")
    pos_weight = (state.get("pos_weight_train_only") or {}).get(frames.endpoint)

    train_ds, train_report = pl.build_graph_dataset(frames.train, frames.endpoints)
    val_ds, val_report = pl.build_graph_dataset(frames.val, frames.endpoints)
    if train_report["n_failed"]:
        print(
            f"warning: {train_report['n_failed']} training molecule(s) failed "
            f"featurization and were excluded (counted in metrics.json)"
        )

    method = str(cfg.get("uncertainty.method", "mc_dropout"))
    ckpt = pl.checkpoint_path(cfg)
    ensemble_histories: list[dict[str, Any]] | None = None

    if method == "ensemble":
        models, ensemble_histories = train_ensemble(
            train_ds,
            val_ds,
            cfg,
            n_tasks=len(frames.endpoints),
            pos_weight=pos_weight,
            checkpoint_dir=ckpt.parent,
        )
        model = models[0]
        history_payload: Any = ensemble_histories
    else:
        model, history = train_gnn(
            train_ds,
            val_ds,
            cfg,
            n_tasks=len(frames.endpoints),
            pos_weight=pos_weight,
            checkpoint_path=ckpt,
        )
        history_payload = history.as_dict()

    record.update_metrics(
        {
            "splits": frames.summary(),
            "model": model.config_summary(),
            "uncertainty_method": method,
            "pos_weight_train_only": pos_weight,
            "featurization": {"train": train_report, "val": val_report},
            "training": history_payload,
            "checkpoint": str(ckpt),
            "test_metrics": not_run("the test split is scored only in evaluate"),
            "limitations": pl.limitations_for(cfg),
        }
    )
    metrics_path = record.write_metrics()

    pl.write_state(
        cfg,
        "gnn.json",
        {
            "fitted_on": "train (weights) and validation (early stopping only)",
            "checkpoint": str(ckpt),
            "n_tasks": len(frames.endpoints),
            "uncertainty_method": method,
            "model": model.config_summary(),
            "ensemble_members": len(ensemble_histories) if ensemble_histories else 1,
            "data_source": record.data_source,
        },
    )

    print(json.dumps(model.config_summary(), indent=2))
    if isinstance(history_payload, dict):
        print(
            f"best epoch {history_payload.get('best_epoch')} "
            f"val ROC-AUC {history_payload.get('best_val_roc_auc')}"
        )
    print(f"checkpoint: {ckpt}")
    print(f"metrics:    {metrics_path}")
    if record.data_source == "fixture":
        print(f"*** {FIXTURE_WARNING} ***")
    return 0


# --------------------------------------------------------------------------
# calibrate
# --------------------------------------------------------------------------

def _load_model(cfg: Config, n_tasks: int) -> tuple[Any, list[Any]]:
    """Load the trained model, plus ensemble members if that method is in use."""
    from .models.gnn import load_checkpoint

    gnn_state = pl.read_state(cfg, "gnn.json", "train-gnn")
    ckpt = Path(gnn_state["checkpoint"])
    model = load_checkpoint(ckpt, cfg, n_tasks=n_tasks)

    models: list[Any] = []
    if str(gnn_state.get("uncertainty_method")) == "ensemble":
        members = int(gnn_state.get("ensemble_members", 1))
        for m in range(members):
            path = ckpt.parent / f"ensemble_member_{m}.pt"
            if path.is_file():
                models.append(load_checkpoint(path, cfg, n_tasks=n_tasks))
        if not models:
            raise FileNotFoundError(
                f"uncertainty.method is 'ensemble' but no member checkpoints were "
                f"found in {ckpt.parent}. Re-run train-gnn."
            )
    return model, models


def cmd_calibrate(cfg: Config, args: argparse.Namespace) -> int:
    from .models.gnn import predict_logits
    from .uncertainty.calibration import fit_temperature
    from .uncertainty.reliability import compute_all, select_score, validate_range

    record = RunRecord("calibrate", cfg)
    record.snapshot()
    print(record.banner())

    frames = pl.load_splits(cfg)
    model, members = _load_model(cfg, len(frames.endpoints))

    # VALIDATION ONLY from here on (hard rule 2).
    val_ds, _ = pl.build_graph_dataset(frames.val, frames.endpoints)
    y_val, m_val = pl.targets_for(frames.val, frames.endpoints)

    if not val_ds:
        raise ValueError(
            "The validation split is empty, so temperature scaling and the "
            "reliability-score choice cannot be fitted. Check split.fractions."
        )

    val_logits = predict_logits(model, val_ds, batch_size=int(cfg.get("gnn.batch_size", 64)))
    calibration = fit_temperature(
        val_logits[:, 0],
        y_val,
        m_val,
        max_iter=int(cfg.get("calibration.max_iter", 200)),
        lr=float(cfg.get("calibration.lr", 0.01)),
        fitted_on="validation",
    )
    temperature = (
        calibration.temperature if str(cfg.get("calibration.method", "temperature")) != "none" else 1.0
    )
    if calibration.note:
        print(f"calibration note: {calibration.note}")

    passes, p_bar, info = pl.stochastic_probabilities(
        model, val_ds, cfg, temperature, models=members
    )
    scores = compute_all(passes)
    validate_range(scores)
    selection = select_score(
        scores,
        y_val,
        p_bar,
        m_val,
        candidates=list(cfg.get("reliability.candidates", ["r1", "r2", "r3"])),
        tie_break_order=list(cfg.get("reliability.tie_break_order", ["r1", "r2", "r3"])),
        selected_on="validation",
    )
    if selection.note:
        print(f"reliability selection note: {selection.note}")

    from .eval.metrics import predictive_metrics

    val_metrics = predictive_metrics(
        y_val, p_bar, m_val, n_bins=int(cfg.get("eval.ece_bins", 15))
    )

    record.update_metrics(
        {
            "splits": frames.summary(),
            "calibration": calibration.as_dict(),
            "uncertainty": info,
            "reliability_selection": selection.as_dict(),
            "validation_metrics": val_metrics,
            "test_metrics": not_run("the test split is scored only in evaluate"),
            "limitations": pl.limitations_for(cfg),
        }
    )
    metrics_path = record.write_metrics()

    pl.write_state(
        cfg,
        "calibration.json",
        {
            "fitted_on": "validation",
            "temperature": temperature,
            "calibration": calibration.as_dict(),
            "reliability_score": selection.selected,
            "reliability_selection": selection.as_dict(),
            "uncertainty": info,
            "data_source": record.data_source,
        },
    )

    print(f"temperature (validation fit): {temperature:.6f}")
    print(f"reliability score selected:   {selection.selected}")
    print(json.dumps(selection.as_dict(), indent=2, default=str))
    print(f"metrics: {metrics_path}")
    if record.data_source == "fixture":
        print(f"*** {FIXTURE_WARNING} ***")
    return 0


# --------------------------------------------------------------------------
# route
# --------------------------------------------------------------------------

def cmd_route(cfg: Config, args: argparse.Namespace) -> int:
    from .gate.routing import build_routing_table, routing_summary
    from .gate.threshold import threshold_from_config
    from .retrieval.structural import select_fingerprint

    record = RunRecord("route", cfg)
    record.snapshot()
    print(record.banner())

    frames = pl.load_splits(cfg)
    calib = pl.read_state(cfg, "calibration.json", "calibrate")
    model, members = _load_model(cfg, len(frames.endpoints))
    temperature = float(calib["temperature"])
    score_name = str(calib["reliability_score"])

    # tau is fitted on VALIDATION ONLY (hard rule 2).
    val_ds, _ = pl.build_graph_dataset(frames.val, frames.endpoints)
    y_val, m_val = pl.targets_for(frames.val, frames.endpoints)
    val_passes, val_p, _ = pl.stochastic_probabilities(
        model, val_ds, cfg, temperature, models=members
    )
    val_rel = pl.reliability_from_passes(val_passes, score_name)
    val_errors = ((val_p >= 0.5).astype(float) != y_val).astype(float)

    threshold = threshold_from_config(val_rel, val_errors, cfg, mask=m_val)
    print(json.dumps(threshold.as_dict(), indent=2, default=str))
    if isinstance(threshold.tau, dict):
        record.update_metrics(
            {
                "gate_threshold": threshold.tau,
                "threshold_selection": threshold.as_dict(),
                "limitations": pl.limitations_for(cfg),
            }
        )
        record.write_metrics()
        print(
            "\nERROR: tau could not be selected. Nothing was routed. "
            "See metrics.json for the reason."
        )
        return 1
    tau = threshold.tau_value

    # The fingerprint for retrieval is also chosen on VALIDATION ONLY.
    fingerprint = select_fingerprint(frames.train, frames.val, frames.endpoint, cfg)
    if fingerprint.note:
        print(f"fingerprint selection note: {fingerprint.note}")

    # Routing is applied to the validation split here; evaluate routes test.
    routing = build_routing_table(
        inchikeys=frames.val["inchikey"].astype(str).tolist(),
        smiles=frames.val["smiles"].astype(str).tolist(),
        predictions=(val_p >= 0.5).astype(int),
        calibrated_probabilities=val_p,
        reliability=val_rel,
        tau=tau,
        reliability_score_name=score_name,
        threshold_mode=threshold.mode_used,
        model_version=pl.model_version_string(cfg),
        config_version=pl.config_version_string(cfg),
        labels=y_val,
        label_mask=m_val,
    )
    routing_path = record.write_table("routing.csv", routing)
    summary = routing_summary(routing)

    from .gate.metrics import compare_policies

    policies = compare_policies(
        routing["route"].to_numpy(),
        val_errors,
        m_val,
        random_repeats=int(cfg.get("gate.random_policy_repeats", 20)),
        seed=int(cfg.get("run.seed")),
    )

    record.update_metrics(
        {
            "splits": frames.summary(),
            "gate_threshold": tau,
            "gate_threshold_mode": threshold.mode_used,
            "threshold_selection": threshold.as_dict(),
            "retrieval_fingerprint_selection": fingerprint.as_dict(),
            "routing_validation_summary": summary,
            "routing_policies_validation": policies,
            "routing_csv": str(routing_path),
            "test_metrics": not_run("the test split is scored only in evaluate"),
            "limitations": pl.limitations_for(cfg),
        }
    )
    metrics_path = record.write_metrics()

    pl.write_state(
        cfg,
        "gate.json",
        {
            "fitted_on": "validation",
            "tau": tau,
            "mode_requested": threshold.mode_requested,
            "mode_used": threshold.mode_used,
            "reliability_score": score_name,
            "threshold_selection": threshold.as_dict(),
            "data_source": record.data_source,
        },
    )
    pl.write_state(
        cfg,
        "retrieval.json",
        {
            "fitted_on": "validation",
            "fingerprint": fingerprint.selected,
            "selection": fingerprint.as_dict(),
            "structural_parameters": cfg.get("retrieval.structural", {}),
            "data_source": record.data_source,
        },
    )

    print(f"\ntau = {tau:.6f} (mode {threshold.mode_used})")
    print(f"retrieval fingerprint: {fingerprint.selected}")
    print(json.dumps(summary, indent=2, default=str))
    print(f"routing.csv: {routing_path}")
    print(f"metrics:     {metrics_path}")
    if record.data_source == "fixture":
        print(f"*** {FIXTURE_WARNING} ***")
    return 0


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------

def cmd_evaluate(cfg: Config, args: argparse.Namespace) -> int:
    """The only stage that reads the test split."""
    from .eval.bootstrap import aggregate_over_seeds, bootstrap_bundle
    from .eval.metrics import (
        predictive_metrics,
        reliability_diagram,
        risk_coverage_curve,
    )
    from .eval.report import render_evaluation
    from .gate.metrics import compare_policies
    from .gate.routing import (
        assert_predictions_unchanged,
        build_routing_table,
        routing_summary,
    )
    from .models.gnn import predict_logits, set_seed

    record = RunRecord("evaluate", cfg)
    record.snapshot()
    print(record.banner())

    frames = pl.load_splits(cfg)
    calib = pl.read_state(cfg, "calibration.json", "calibrate")
    gate = pl.read_state(cfg, "gate.json", "route")
    retrieval_state = pl.read_state(cfg, "retrieval.json", "route")

    temperature = float(calib["temperature"])
    score_name = str(calib["reliability_score"])
    tau = float(gate["tau"])

    model, members = _load_model(cfg, len(frames.endpoints))
    test_ds, test_report = pl.build_graph_dataset(frames.test, frames.endpoints)
    if not test_ds:
        raise ValueError(
            "The test split produced no featurizable molecules; nothing to "
            "evaluate. Check split.fractions and the processed dataset."
        )
    if test_report["n_failed"]:
        print(
            f"warning: {test_report['n_failed']} test molecule(s) failed "
            f"featurization and were excluded (counted in metrics.json)"
        )

    y_test, m_test = pl.targets_for(frames.test, frames.endpoints)
    n_bins = int(cfg.get("eval.ece_bins", 15))

    # --- multi-seed aggregation (model init only, DEVIATIONS D-02) ---
    seeds = list(cfg.get("run.eval_seeds", [int(cfg.get("run.seed"))]))
    per_seed_probs: dict[int, np.ndarray] = {}
    per_seed_rel: dict[int, np.ndarray] = {}
    for seed in seeds:
        set_seed(int(seed))
        passes, p_bar, _ = pl.stochastic_probabilities(
            model, test_ds, cfg, temperature, models=members
        )
        per_seed_probs[int(seed)] = p_bar
        per_seed_rel[int(seed)] = pl.reliability_from_passes(passes, score_name)

    primary_seed = int(seeds[0])
    p_test = per_seed_probs[primary_seed]
    rel_test = per_seed_rel[primary_seed]
    errors = ((p_test >= 0.5).astype(float) != y_test).astype(float)

    # --- predictive and calibration metrics ---
    test_metrics = predictive_metrics(y_test, p_test, m_test, n_bins=n_bins)
    diagram = reliability_diagram(y_test, p_test, m_test, n_bins=n_bins)
    curve = risk_coverage_curve(
        y_test,
        p_test,
        rel_test,
        m_test,
        n_points=int(cfg.get("eval.risk_coverage_points", 50)),
    )

    boot = bootstrap_bundle(
        y_test,
        p_test,
        m_test,
        resamples=int(cfg.get("eval.bootstrap.resamples", 1000)),
        confidence_level=float(cfg.get("eval.bootstrap.confidence_level", 0.95)),
        seed=int(cfg.get("eval.bootstrap.seed", 0)),
        n_bins=n_bins,
    )

    seed_aggregates = {}
    for name in ("roc_auc", "pr_auc", "brier"):
        from .eval import metrics as _m

        fn = getattr(_m, name)
        seed_aggregates[name] = aggregate_over_seeds(
            {s: fn(y_test, probs, m_test) for s, probs in per_seed_probs.items()},
            metric_path=f"test.{name}",
        )

    # --- routing on the test split, with the VALIDATION-fitted tau ---
    routing = build_routing_table(
        inchikeys=frames.test["inchikey"].astype(str).tolist(),
        smiles=frames.test["smiles"].astype(str).tolist(),
        predictions=(p_test >= 0.5).astype(int),
        calibrated_probabilities=p_test,
        reliability=rel_test,
        tau=tau,
        reliability_score_name=score_name,
        threshold_mode=str(gate.get("mode_used", "unknown")),
        model_version=pl.model_version_string(cfg),
        config_version=pl.config_version_string(cfg),
        labels=y_test,
        label_mask=m_test,
    )
    routing_before = routing.copy(deep=True)

    policies = compare_policies(
        routing["route"].to_numpy(),
        errors,
        m_test,
        random_repeats=int(cfg.get("gate.random_policy_repeats", 20)),
        seed=int(cfg.get("run.seed")),
    )

    # --- retrieval over the routed cases, then prove the prediction held ---
    evidence_rows, latency = _run_retrieval_for_frame(
        cfg, frames, routing, retrieval_state, record.data_source
    )
    assert_predictions_unchanged(
        routing_before, routing, context="structural and literature retrieval"
    )

    routing_path = record.write_table("routing.csv", routing)
    predictions_csv = pd.DataFrame(
        {
            "inchikey": routing["inchikey"],
            "smiles": routing["smiles"],
            "prediction": routing["prediction"],
            "calibrated_probability": routing["calibrated_probability"],
            "reliability": routing["reliability"],
            "route": routing["route"],
            "label": routing.get("label"),
            "label_observed": routing.get("label_observed"),
        }
    )
    predictions_path = record.write_table("predictions.csv", predictions_csv)
    evidence_path = record.write_table("evidence.csv", pd.DataFrame(evidence_rows))

    record.update_metrics(
        {
            "splits": frames.summary(),
            "gate_threshold": tau,
            "gate_threshold_mode": str(gate.get("mode_used", "unknown")),
            "reliability_score": score_name,
            "calibration_temperature": temperature,
            "retrieval_fingerprint": retrieval_state.get("fingerprint"),
            "featurization_test": test_report,
            "test_metrics": test_metrics,
            "reliability_diagram": diagram,
            "risk_coverage": curve,
            "bootstrap": boot,
            "seed_aggregates": seed_aggregates,
            "eval_seeds": seeds,
            "routing_summary": routing_summary(routing),
            "routing_policies": policies,
            "latency": latency,
            "prediction_immutability_check": "passed",
            "outputs": {
                "routing_csv": str(routing_path),
                "predictions_csv": str(predictions_path),
                "evidence_csv": str(evidence_path),
            },
            "limitations": pl.limitations_for(cfg),
        }
    )
    metrics_path = record.write_metrics()

    from .runrecord import load_metrics

    print()
    print(render_evaluation(load_metrics(metrics_path)))
    print(f"metrics:        {metrics_path}")
    print(f"predictions:    {predictions_path}")
    print(f"routing:        {routing_path}")
    print(f"evidence:       {evidence_path}")
    return 0


def _run_retrieval_for_frame(
    cfg: Config,
    frames: pl.SplitFrames,
    routing: pd.DataFrame,
    retrieval_state: dict[str, Any],
    data_source: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrieve evidence for every routed molecule. Never writes predictions."""
    from .retrieval.evidence_flag import flag_from_config
    from .retrieval.literature import LiteratureRetriever, load_corpus, retrieve_literature
    from .retrieval.structural import build_index_from_config

    index = build_index_from_config(
        frames.train, frames.endpoint, str(retrieval_state["fingerprint"]), cfg
    )
    passages, corpus_report = load_corpus(cfg.get("retrieval.literature.corpus_path"))
    retriever = LiteratureRetriever(
        passages, retriever=str(cfg.get("retrieval.literature.retriever", "bm25"))
    )
    top_k = int(cfg.get("retrieval.structural.top_k", 5))

    rows: list[dict[str, Any]] = []
    fast_times: list[float] = []
    evidence_times: list[float] = []

    for row in routing.itertuples():
        start = time.perf_counter()
        structural = index.query(
            row.smiles, query_inchikey=str(row.inchikey), top_k=top_k
        )
        flag = flag_from_config(structural.neighbors, int(row.prediction), cfg)
        literature = retrieve_literature(
            cfg,
            frames.endpoint,
            inchikey=str(row.inchikey),
            retriever=retriever,
        )
        elapsed = time.perf_counter() - start
        (evidence_times if row.route == "EVIDENCE" else fast_times).append(elapsed)

        rows.append(
            {
                "inchikey": row.inchikey,
                "smiles": row.smiles,
                # Model output is copied read-only for traceability.
                "prediction": int(row.prediction),
                "calibrated_probability": float(row.calibrated_probability),
                "reliability": float(row.reliability),
                "route": row.route,
                # Evidence lives in its own columns.
                "evidence_flag": flag.flag,
                "evidence_flag_explanation": flag.explanation,
                "n_structural_neighbors": len(structural.neighbors),
                "structural_top_similarity": (
                    structural.neighbors[0].similarity if structural.neighbors else None
                ),
                "structural_neighbor_ids": "|".join(
                    n.inchikey for n in structural.neighbors
                ),
                "structural_message": structural.as_dict()["message"],
                "n_literature_passages": len(literature.passages),
                "literature_passage_ids": "|".join(
                    p.passage.passage_id for p in literature.passages
                ),
                "literature_message": literature.as_dict()["message"],
                "summary_provider": "none",
                "data_source": data_source,
            }
        )

    # Latency is not a result on fixture runs (DEVIATIONS D-08).
    if data_source == "fixture":
        latency: dict[str, Any] = {
            "fast_path_seconds": not_run("fixture_run"),
            "evidence_path_seconds": not_run("fixture_run"),
            "note": "latency is measured only when data_source is tox21",
        }
    else:
        latency = {
            "fast_path_seconds": {
                "mean": float(np.mean(fast_times)) if fast_times else None,
                "n": len(fast_times),
            },
            "evidence_path_seconds": {
                "mean": float(np.mean(evidence_times)) if evidence_times else None,
                "n": len(evidence_times),
            },
            "note": (
                "retrieval ran for every molecule so the two paths are "
                "comparable; in deployment the fast path would skip retrieval"
            ),
        }
    latency["corpus"] = corpus_report
    return rows, latency


# --------------------------------------------------------------------------
# predict
# --------------------------------------------------------------------------

def predict_one(cfg: Config, smiles: str, *, with_summary: bool = False) -> dict[str, Any]:
    """Full prediction payload for one SMILES. Used by the CLI and the demo."""
    from .data.standardize import StandardizedMolecule, standardize_smiles
    from .explain.provider import SummaryPayload, make_provider
    from .explain.validator import generate_validated_summary
    from .features.graphs import mol_to_data
    from .gate.routing import route_one
    from .retrieval.evidence_flag import flag_from_config
    from .retrieval.literature import retrieve_literature
    from .retrieval.structural import build_index_from_config

    std = standardize_smiles(
        smiles,
        sanitize=bool(cfg.get("standardize.sanitize", True)),
        keep_largest_fragment=bool(cfg.get("standardize.keep_largest_fragment", True)),
        remove_stereo=bool(cfg.get("standardize.remove_stereo", False)),
        canonical=bool(cfg.get("standardize.canonical_smiles", True)),
        compute_inchikey=bool(cfg.get("standardize.compute_inchikey", True)),
    )
    if not isinstance(std, StandardizedMolecule):
        raise ValueError(
            f"Invalid SMILES {smiles!r}: {std.stage} stage failed - {std.reason}. "
            f"Fix the input and try again."
        )

    frames = pl.load_splits(cfg)
    calib = pl.read_state(cfg, "calibration.json", "calibrate")
    gate = pl.read_state(cfg, "gate.json", "route")
    retrieval_state = pl.read_state(cfg, "retrieval.json", "route")

    model, members = _load_model(cfg, len(frames.endpoints))
    temperature = float(calib["temperature"])
    score_name = str(calib["reliability_score"])
    tau = float(gate["tau"])

    data = mol_to_data(
        std.canonical_smiles,
        np.zeros(len(frames.endpoints), dtype=np.float32),
        np.zeros(len(frames.endpoints), dtype=bool),
        inchikey=std.inchikey,
    )
    passes, p_bar, info = pl.stochastic_probabilities(
        model, [data], cfg, temperature, models=members
    )
    probability = float(p_bar[0])
    reliability = float(pl.reliability_from_passes(passes, score_name)[0])
    prediction = int(probability >= 0.5)

    decision = route_one(reliability, tau)

    # --- retrieval; cannot touch the three values above (hard rule 4) ---
    index = build_index_from_config(
        frames.train, frames.endpoint, str(retrieval_state["fingerprint"]), cfg
    )
    structural = index.query(
        std.canonical_smiles,
        query_inchikey=std.inchikey,
        top_k=int(cfg.get("retrieval.structural.top_k", 5)),
    )
    flag = flag_from_config(structural.neighbors, prediction, cfg)
    literature = retrieve_literature(cfg, frames.endpoint, inchikey=std.inchikey)

    payload: dict[str, Any] = {
        "data_source": detect_data_source(cfg),
        "endpoint": frames.endpoint,
        "input_smiles": smiles,
        "smiles": std.canonical_smiles,
        "inchikey": std.inchikey,
        "disclaimer": DISCLAIMER,
        "model_output": {
            "prediction": prediction,
            "predicted_label": "active" if prediction else "inactive",
            "calibrated_probability": probability,
            "reliability": reliability,
            "reliability_score": score_name,
            "temperature": temperature,
            "uncertainty": info,
            "immutable": True,
        },
        "route": {
            "route": decision.route,
            "reason": decision.reason,
            "tau": tau,
            "threshold_mode": str(gate.get("mode_used", "unknown")),
        },
        "structural_evidence": structural.as_dict(),
        "evidence_flag": flag.as_dict(),
        "literature_evidence": literature.as_dict(),
        "generated_summary": None,
    }
    if detect_data_source(cfg) == "fixture":
        payload["fixture_warning"] = FIXTURE_WARNING

    if with_summary:
        summary_payload = SummaryPayload(
            prediction=prediction,
            calibrated_probability=probability,
            reliability=reliability,
            reliability_score_name=score_name,
            route=decision.route,
            evidence_flag=flag.flag,
            flag_explanation=flag.explanation,
            endpoint=frames.endpoint,
            structural_neighbors=structural.as_dict()["neighbors"],
            literature_passages=literature.as_dict()["passages"],
            structural_message=structural.as_dict()["message"],
            literature_message=literature.as_dict()["message"],
            data_source=payload["data_source"],
        )
        payload["generated_summary"] = generate_validated_summary(
            make_provider(cfg), summary_payload
        )

    # The model output must be byte-identical to what was computed above.
    assert payload["model_output"]["prediction"] == prediction
    assert payload["model_output"]["calibrated_probability"] == probability
    assert payload["model_output"]["reliability"] == reliability
    return payload


def cmd_predict(cfg: Config, args: argparse.Namespace) -> int:
    from .eval.report import render_prediction

    try:
        payload = predict_one(cfg, args.smiles, with_summary=bool(args.summary))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(render_prediction(payload))
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
        print(f"\nJSON written to {path}")
    return 0


# --------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------

def cmd_export_audit(cfg: Config, args: argparse.Namespace) -> int:
    from .eval.audit import export_audit_sheet
    from .runrecord import latest_run

    record = RunRecord("export-audit", cfg)
    record.snapshot()
    print(record.banner())

    run_dir = Path(args.run_dir) if args.run_dir else latest_run(
        cfg.get("run.output_root", "outputs/runs"), stage="evaluate"
    )
    evidence_path = Path(run_dir) / "evidence.csv"
    if not evidence_path.is_file():
        raise FileNotFoundError(
            f"No evidence.csv in {run_dir}. Run `evaluate` first, or pass "
            f"--run-dir pointing at an evaluate run."
        )
    cases = pd.read_csv(evidence_path)

    out_path = Path(args.out) if args.out else record.dir / "audit_sheet.csv"
    path, report = export_audit_sheet(
        cases,
        out_path,
        sample_size=int(cfg.get("eval.audit.sample_size", 60)),
        stratify_by=list(cfg.get("eval.audit.stratify_by", ["route"])),
        seed=int(cfg.get("eval.audit.seed", 0)),
        data_source=record.data_source,
    )
    record.update_metrics({"audit_export": report, "limitations": pl.limitations_for(cfg)})
    record.write_metrics()

    print(json.dumps(report, indent=2))
    print(f"\naudit sheet: {path}")
    print(
        "Copy it twice (audit_reviewer_a.csv, audit_reviewer_b.csv), have two "
        "reviewers fill it independently per docs/audit_rubric.md, then run "
        "score-audit."
    )
    return 0


def cmd_score_audit(cfg: Config, args: argparse.Namespace) -> int:
    from .eval.audit import score_audit

    record = RunRecord("score-audit", cfg)
    record.snapshot()
    print(record.banner())

    result = score_audit(args.sheet_a, args.sheet_b)
    record.update_metrics({"audit_scores": result, "limitations": pl.limitations_for(cfg)})
    path = record.write_metrics()

    print(json.dumps(result, indent=2, default=str))
    print(f"\nmetrics: {path}")
    return 0


# --------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------

DEFAULT_CONFIG = "configs/default.yaml"


def build_parser() -> argparse.ArgumentParser:
    # `--config` is accepted both before and after the subcommand, because the
    # documented form puts it after (`cli prepare-data --config ...`) while
    # argparse would otherwise only accept it before.
    # The default is SUPPRESS, not None: a shared parent argument with a real
    # default would be re-applied by the subparser and clobber a value given
    # before the subcommand. With SUPPRESS the attribute is set only where it
    # was actually passed.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help=f"path to the YAML config (default: {DEFAULT_CONFIG})",
    )

    parser = argparse.ArgumentParser(
        prog="python -m molgate.cli",
        parents=[common],
        description=(
            "Confidence-gated retrieval-augmented molecular property "
            f"prediction. {DISCLAIMER}"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help_text, parents=[common])

    add("prepare-data", "raw CSV -> processed dataset + scaffold split")
    add("train-baselines", "Random Forest and XGBoost on fingerprints")
    add("train-gnn", "train the GNN (early stopping on validation)")
    add("calibrate", "temperature + reliability score, validation only")
    add("route", "select tau and route, validation only")
    add("evaluate", "score the held-out test split (once)")

    p_predict = add("predict", "predict for one SMILES")
    p_predict.add_argument("--smiles", required=True, help="input SMILES string")
    p_predict.add_argument("--json-out", default=None, help="also write JSON here")
    p_predict.add_argument(
        "--summary",
        action="store_true",
        help="also generate the optional validated summary",
    )

    p_export = add("export-audit", "export an empty audit sheet")
    p_export.add_argument("--run-dir", default=None, help="an evaluate run directory")
    p_export.add_argument("--out", default=None, help="output CSV path")

    p_score = add("score-audit", "score two filled audit sheets")
    p_score.add_argument("--sheet-a", required=True, dest="sheet_a")
    p_score.add_argument("--sheet-b", required=True, dest="sheet_b")

    return parser


COMMANDS = {
    "prepare-data": cmd_prepare_data,
    "train-baselines": cmd_train_baselines,
    "train-gnn": cmd_train_gnn,
    "calibrate": cmd_calibrate,
    "route": cmd_route,
    "evaluate": cmd_evaluate,
    "predict": cmd_predict,
    "export-audit": cmd_export_audit,
    "score-audit": cmd_score_audit,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config.load(getattr(args, "config", None) or DEFAULT_CONFIG)
    handler = COMMANDS[args.command]
    try:
        return handler(cfg, args)
    except (FileNotFoundError, ValueError, AssertionError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
