"""Lightweight demo.

Streamlit if it is installed (`pip install -e ".[demo]"`), otherwise the same
labelled sections in the terminal. The point of the demo is that a reader can
always tell MODEL OUTPUT from RETRIEVED context from GENERATED text, so the
section labels and the separation between them are the design, not decoration.

    streamlit run scripts/demo.py -- --config configs/default.yaml
    python scripts/demo.py --config configs/default.yaml --smiles "CCO"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgate import DISCLAIMER, FIXTURE_WARNING  # noqa: E402
from molgate.cli import predict_one  # noqa: E402
from molgate.config import Config  # noqa: E402
from molgate.eval.report import render_prediction  # noqa: E402
from molgate.runrecord import detect_data_source  # noqa: E402


def run_terminal(config_path: str, smiles: str) -> int:
    cfg = Config.load(config_path)
    try:
        payload = predict_one(cfg, smiles, with_summary=True)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(render_prediction(payload))
    return 0


def run_streamlit(config_path: str) -> None:  # pragma: no cover - UI code
    import streamlit as st

    st.set_page_config(page_title="molgate demo", layout="wide")
    st.title("Confidence-gated retrieval-augmented property prediction")

    cfg = Config.load(config_path)
    data_source = detect_data_source(cfg)
    if data_source == "fixture":
        st.error(f"**{FIXTURE_WARNING}** — nothing on this page is a Tox21 result.")
    st.warning(DISCLAIMER)

    st.caption(
        f"config: `{config_path}` · endpoint: `{cfg.get('data.endpoint')}` · "
        f"data_source: `{data_source}`"
    )

    smiles = st.text_input("SMILES", value="CCO")
    want_summary = st.checkbox("Generate the optional summary", value=True)

    if not st.button("Predict"):
        st.stop()

    try:
        payload = predict_one(cfg, smiles, with_summary=want_summary)
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
        st.stop()

    st.caption(
        f"input `{payload['input_smiles']}` → standardized "
        f"`{payload['smiles']}` (InChIKey `{payload['inchikey']}`)"
    )

    # --- MODEL OUTPUT ---
    st.header("MODEL OUTPUT")
    st.caption("Produced by the GNN. Never altered by anything below.")
    model = payload["model_output"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", model["predicted_label"], f"class {model['prediction']}")
    c2.metric("Calibrated probability", f"{model['calibrated_probability']:.3f}")
    c3.metric(f"Reliability ({model['reliability_score']})", f"{model['reliability']:.3f}")
    st.caption(
        f"calibration temperature {model['temperature']:.4f} · "
        f"uncertainty {model['uncertainty']}"
    )

    # --- ROUTE ---
    st.header("ROUTE")
    route = payload["route"]
    st.write(f"**{route['route']}** — {route['reason']}")
    st.caption(f"tau = {route['tau']:.4f}, selected on validation in {route['threshold_mode']} mode")

    # --- RETRIEVED STRUCTURAL EVIDENCE ---
    st.header("RETRIEVED STRUCTURAL EVIDENCE")
    st.caption(
        "Retrieved from the training index. Context for a reviewer, not a "
        "correction to the prediction."
    )
    flag = payload["evidence_flag"]
    st.info(f"Evidence flag: **{flag['flag']}** (advisory only) — {flag['explanation']}")
    neighbors = payload["structural_evidence"]["neighbors"]
    if neighbors:
        st.dataframe(neighbors, use_container_width=True)
    else:
        st.write(payload["structural_evidence"]["message"])

    # --- RETRIEVED LITERATURE ---
    st.header("RETRIEVED LITERATURE")
    st.caption("Retrieved from the local corpus only. Nothing is downloaded or invented.")
    passages = payload["literature_evidence"]["passages"]
    if passages:
        st.dataframe(passages, use_container_width=True)
    else:
        st.write(payload["literature_evidence"]["message"])

    # --- GENERATED SUMMARY ---
    st.header("GENERATED SUMMARY (optional)")
    summary = payload.get("generated_summary")
    if not summary:
        st.write("not run")
    else:
        st.caption(
            f"GENERATED TEXT — provider used: {summary['provider_used']} "
            f"(requested {summary['provider_requested']})"
        )
        if summary["fell_back"]:
            st.warning(
                "Fell back to the deterministic template: "
                + "; ".join(summary["fallback_reasons"])
            )
        st.write(summary["summary"])
        with st.expander("Validation detail"):
            st.json(summary["validation"])

    if data_source == "fixture":
        st.error(f"**{FIXTURE_WARNING}**")
    st.warning(DISCLAIMER)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"molgate demo. {DISCLAIMER}")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--smiles",
        default=None,
        help="run once in the terminal instead of starting the Streamlit app",
    )
    args = parser.parse_args(argv)

    if args.smiles:
        return run_terminal(args.config, args.smiles)

    try:
        import streamlit  # noqa: F401
    except ImportError:
        print(
            "Streamlit is not installed, so the interactive demo is unavailable.\n"
            'Install it with: pip install -e ".[demo]"\n'
            "Or run the terminal demo:\n"
            f"  python scripts/demo.py --config {args.config} --smiles \"CCO\"",
            file=sys.stderr,
        )
        return 1

    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:  # pragma: no cover - older streamlit
        get_script_run_ctx = lambda: None  # noqa: E731

    if get_script_run_ctx() is None:
        print(
            "Start the demo with Streamlit:\n"
            f"  streamlit run scripts/demo.py -- --config {args.config}\n"
            "Or run it once in the terminal:\n"
            f"  python scripts/demo.py --config {args.config} --smiles \"CCO\"",
            file=sys.stderr,
        )
        return 1

    run_streamlit(args.config)  # pragma: no cover
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
