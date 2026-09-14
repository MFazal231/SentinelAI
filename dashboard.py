#!/usr/bin/env python3
"""
SentinelAI dashboard.

    streamlit run dashboard.py

Five panels over the outputs of the last pipeline run: overview, dataset audit,
model evaluation, robustness, and explainability. Reads from outputs/ rather than
recomputing, so the dashboard is a view onto a run rather than a second
implementation of it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import config

st.set_page_config(page_title="SentinelAI", layout="wide")


def load_csv(name):
    p = config.TABLES / name
    return pd.read_csv(p) if p.exists() else None


def load_manifest():
    p = config.TABLES / "run_manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def show_figure(name, caption):
    p = config.FIGURES / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)
    else:
        st.info(f"{name} not found. Run the pipeline first.")


manifest = load_manifest()
profile = load_csv("reliability_profile.csv")

st.title("SentinelAI")
st.caption("Red-team benchmarking for ML-based network intrusion detection")

if manifest is None:
    st.warning(
        "No run found. Generate results first:\n\n"
        "```bash\npython make_synthetic.py\n"
        "python run_pipeline.py --data-dir data/synthetic\n```"
    )
    st.stop()

tabs = st.tabs(["Overview", "Dataset audit", "Model evaluation",
                "Robustness", "Explainability"])

# ----------------------------------------------------------------------
with tabs[0]:
    st.subheader("Reliability profile")
    st.write(
        "Each bar is the same trained detector under a different condition. "
        "The distance between the first bar and the lowest is the gap between "
        "benchmark performance and operational reliability."
    )

    if profile is not None and len(profile):
        base = float(profile.iloc[0]["score"])
        worst = float(profile["score"].min())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Reference model", manifest.get("reference_model", "-"))
        c2.metric("Benchmark macro-F1", f"{base:.4f}")
        c3.metric("Worst condition", f"{worst:.4f}",
                  delta=f"{worst - base:.4f}", delta_color="inverse")
        c4.metric("Relative drop", f"{100 * (base - worst) / max(base, 1e-9):.1f}%")

    show_figure("figure5_profile.png", "Reliability profile across conditions")

    if profile is not None:
        st.dataframe(profile, use_container_width=True, hide_index=True)

    per_class = load_csv("per_class_f1.csv")
    if per_class is not None:
        st.subheader("Per-class F1 by condition")
        st.write(
            "The core argument of the project sits in this table. A failure "
            "confined to small classes is invisible in aggregate accuracy and "
            "obvious here."
        )
        st.dataframe(per_class.style.format(precision=3).background_gradient(
            cmap="RdYlGn", vmin=0, vmax=1,
            subset=[c for c in per_class.columns if c != "class"]),
            use_container_width=True)

# ----------------------------------------------------------------------
with tabs[1]:
    st.subheader("Dataset and protocol audit")
    a = manifest.get("audit", {})
    dup, deg = a.get("duplicates", {}), a.get("degenerate", {})
    overlap = a.get("train_test_overlap") or {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows audited", f"{dup.get('rows', 0):,}")
    c2.metric("Exact duplicates", f"{dup.get('exact_duplicates', 0):,}",
              f"{dup.get('exact_duplicate_pct', 0)}%")
    c3.metric("Train/test overlap", f"{overlap.get('rows_also_in_train', 0):,}",
              f"{overlap.get('overlap_pct', 0)}%", delta_color="inverse")
    c4.metric("All-zero rows", f"{deg.get('all_zero_rows', 0):,}")

    if dup.get("label_conflicting_rows"):
        st.warning(
            f"{dup['label_conflicting_rows']:,} rows have identical features but "
            f"disagreeing labels, across {dup['label_conflicting_groups']:,} groups. "
            "These put an irreducible error floor under every model trained on this data."
        )

    dropped = manifest.get("identifier_columns_dropped", [])
    if dropped:
        st.success(f"Identifier columns removed before training: {', '.join(dropped)}")

    support = load_csv("class_support.csv")
    if support is not None:
        st.subheader("Per-class support")
        small = support[~support["reliable_per_class_metric"]]
        if len(small):
            st.warning(
                "Classes with fewer than 100 rows: "
                + ", ".join(f"{r['class']} ({int(r['count'])})" for _, r in small.iterrows())
                + ". Per-class metrics on these carry a caveat."
            )
        st.dataframe(support, use_container_width=True, hide_index=True)

    leak = load_csv("leakage_screen.csv")
    if leak is not None:
        st.subheader("Leakage screen")
        st.caption(
            "A single feature that predicts the label almost perfectly on its own "
            "is usually an identifier in disguise or a capture artefact. This is a "
            "screen producing candidates for inspection, not a proof."
        )
        st.dataframe(leak.head(20), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
with tabs[2]:
    st.subheader("Model evaluation")
    st.metric("Reference model", manifest.get("reference_model", "-"))
    st.caption("Selected on macro-F1, not accuracy. On a mostly-benign dataset "
               "accuracy would select whichever model is best at the majority class.")
    if profile is not None:
        st.bar_chart(profile.set_index("condition")["score"])
    st.json({k: manifest[k] for k in ("seed", "n_features", "clean", "runtime_seconds")
             if k in manifest})

# ----------------------------------------------------------------------
with tabs[3]:
    st.subheader("Adversarial robustness")
    show_figure("figure2_adversarial.png",
                "Detection F1 and evasion rate under constrained perturbation")
    sweep = load_csv("adversarial_sweep.csv")
    if sweep is not None:
        st.dataframe(sweep, use_container_width=True, hide_index=True)
        st.caption(
            "Perturbation is constrained to attacker-controllable features and "
            "directed toward the benign centroid. Reported as a curve because a "
            "single figure at one magnitude hides the shape of the decline."
        )

    st.subheader("Confidence calibration")
    show_figure("figure3_calibration.png", "Reliability diagram")
    cal = manifest.get("calibration", {})
    if cal.get("conventional"):
        c = cal["conventional"]
        c1, c2, c3 = st.columns(3)
        c1.metric("ECE", f"{c['ece']:.4f}")
        c2.metric("MCE", f"{c['mce']:.4f}")
        c3.metric("Bins", c["n_bins"])
        if c.get("overconfident"):
            st.warning("The model is overconfident: mean confidence exceeds accuracy. "
                       "This is the operationally dangerous direction.")
        if cal.get("shifted"):
            st.info(f"Under distribution shift, ECE moves to {cal['shifted']['ece']:.4f} "
                    f"and MCE to {cal['shifted']['mce']:.4f}.")

# ----------------------------------------------------------------------
with tabs[4]:
    st.subheader("Explainability")
    show_figure("figure4_shap.png", "Mean absolute SHAP value per feature")
    st.caption(
        "SHAP is a per-prediction attribution. This chart averages |SHAP| across "
        "many predictions to give a global view."
    )
    ranking = load_csv("shap_ranking.csv")
    if ranking is not None:
        st.dataframe(ranking.head(25), use_container_width=True, hide_index=True)

    stab = manifest.get("stability")
    if stab:
        st.subheader("Explanation stability")
        c1, c2 = st.columns(2)
        c1.metric(f"Mean top-{config.STABILITY_TOP_K} overlap",
                  f"{stab['mean_top_k_overlap']:.3f}")
        c2.metric("Mean Spearman", f"{stab['mean_spearman']:.3f}")
        st.caption(
            "Measured by retraining on resampled data and comparing feature "
            "rankings. An explanation that reorders freely gives an analyst "
            "nothing to act on, even when the prediction is correct."
        )
