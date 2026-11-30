#!/usr/bin/env python3
"""
SentinelAI dashboard.

    streamlit run dashboard.py

Five panels over the outputs of the last pipeline run: overview, dataset audit,
model evaluation, robustness, and explainability. Reads from outputs/ rather than
recomputing, so the dashboard is a view onto a run rather than a second
implementation of it.

Reporting rules carried over from the paper:
  - Only macro-F1 conditions share the main profile chart. The temporal
    condition is scored on the classes present on both sides of the split
    (on CIC-IDS2017, BENIGN only) and calibration is 1 - ECE; neither is
    commensurable with the macro-F1 bars, so both are shown separately.
  - ECE is always shown with MCE and the bin count. ECE alone looks like
    perfect calibration on this dataset and is not.
  - Anything that is a defect in the data (duplicates, overlap, label
    conflicts) is coloured as a warning, never as a gain.
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

import config

st.set_page_config(page_title="SentinelAI", page_icon="🛡️", layout="wide")

# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
GREEN, LIGHT_GREEN, ORANGE, RED, DARK_RED, GREY = (
    "#2E7D4F", "#7FB069", "#E88B26", "#D9553B", "#A93226", "#5A6875")
CONDITION_COLORS = {
    "Conventional Benchmark": GREEN,
    "Leakage-Aware Evaluation": LIGHT_GREEN,
    "Unfamiliar-Attack": RED,
    "Adversarial Robustness": DARK_RED,
}
# Conditions that are not macro-F1 over all classes, and therefore must not sit
# in the same series as the ones above.
SEPARATE_CONDITIONS = {"Distribution-Shift", "Confidence Calibration", "Explanation Stability"}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: #F7F9FB; border: 1px solid #E3E8EE; border-radius: 10px;
        padding: 14px 16px 10px 16px;
    }
    div[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #5A6875;}
    .sa-sub {color: #5A6875; font-size: 0.95rem; margin-top: -0.6rem;}
    .sa-note {color: #5A6875; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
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


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


manifest = load_manifest()
profile = load_csv("reliability_profile.csv")
per_class = load_csv("per_class_f1.csv")

# ----------------------------------------------------------------------
# Header and sidebar
# ----------------------------------------------------------------------
st.title("🛡️ SentinelAI")
st.markdown('<p class="sa-sub">Red-team benchmarking for ML-based network intrusion '
            'detection: how much of a detector\'s benchmark score survives harder '
            'conditions.</p>', unsafe_allow_html=True)

if manifest is None:
    st.warning(
        "No run found. Generate results first:\n\n"
        "```bash\npython make_synthetic.py\n"
        "python run_pipeline.py --data-dir data/synthetic\n```"
    )
    st.stop()

clean = manifest.get("clean", {})
with st.sidebar:
    st.header("Run details")
    st.markdown(f"**Reference model:** {manifest.get('reference_model', '-')}")
    if clean:
        st.markdown(f"**Flows analysed:** {clean.get('rows_out', 0):,}")
    st.markdown(f"**Features:** {manifest.get('n_features', '-')}")
    st.markdown(f"**Seed:** {manifest.get('seed', '-')}")
    st.markdown(f"**ECE bins:** {manifest.get('ece_bins', config.ECE_BINS)}")
    if "runtime_seconds" in manifest:
        mins = manifest["runtime_seconds"] / 60
        st.markdown(f"**Runtime:** {mins:.0f} min")
    st.divider()
    st.caption("Every figure is the same trained detector under a different "
               "condition. Results are reported per class and per condition, "
               "never as one headline number.")

tabs = st.tabs(["Overview", "Dataset audit", "Model evaluation",
                "Robustness", "Explainability"])

# Split the profile into comparable (macro-F1) and separately reported rows.
main_profile, side_profile = None, None
if profile is not None and len(profile):
    main_profile = profile[~profile["condition"].isin(SEPARATE_CONDITIONS)].copy()
    side_profile = profile[profile["condition"].isin(SEPARATE_CONDITIONS)].copy()

# ----------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------
with tabs[0]:
    st.subheader("Reliability profile")
    st.write(
        "Each bar is the same trained detector under a different condition, "
        "measured in macro-F1. The distance between the first bar and the lowest "
        "is the gap between benchmark performance and operational reliability."
    )

    if main_profile is not None and len(main_profile):
        base = float(main_profile.iloc[0]["score"])
        worst_row = main_profile.loc[main_profile["score"].idxmin()]
        worst = float(worst_row["score"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Reference model", manifest.get("reference_model", "-"))
        c2.metric("Benchmark macro-F1", f"{base:.4f}")
        c3.metric(f"Worst: {worst_row['condition']}", f"{worst:.4f}",
                  delta=f"{worst - base:.4f}", delta_color="normal")
        c4.metric("Relative drop", pct((base - worst) / max(base, 1e-9)))

        chart_df = main_profile.assign(pct_score=100 * main_profile["score"])
        bars = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=70).encode(
            x=alt.X("condition:N", sort=list(chart_df["condition"]), title=None,
                    axis=alt.Axis(labelAngle=0, labelFontSize=12, labelLimit=200)),
            y=alt.Y("pct_score:Q", title="Macro-F1 (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("condition:N", legend=None,
                            scale=alt.Scale(domain=list(CONDITION_COLORS),
                                            range=list(CONDITION_COLORS.values()))),
            tooltip=[alt.Tooltip("condition:N", title="Condition"),
                     alt.Tooltip("score:Q", title="Macro-F1", format=".4f")],
        )
        labels = bars.mark_text(dy=-10, fontSize=14, fontWeight="bold").encode(
            text=alt.Text("pct_score:Q", format=".1f"), color=alt.value("#222"))
        ref = alt.Chart(pd.DataFrame({"y": [100 * base]})).mark_rule(
            strokeDash=[5, 4], color=GREY).encode(y="y:Q")
        st.altair_chart((bars + labels + ref).properties(height=380), use_container_width=True)
        st.caption("Dashed line: conventional benchmark. Only macro-F1 conditions "
                   "are plotted together.")

    if side_profile is not None and len(side_profile):
        st.markdown("##### Reported separately (not comparable with the bars above)")
        cols = st.columns(len(side_profile))
        notes = {
            "Distribution-Shift": ("Benign traffic drift",
                                   "F1 on classes present on both sides of the "
                                   "Mon–Wed / Thu–Fri split. CIC-IDS2017 runs one "
                                   "attack family per day, so only BENIGN qualifies."),
            "Confidence Calibration": ("Calibration (1 − ECE)",
                                       "Looks near-perfect, but see MCE in the "
                                       "Robustness tab."),
            "Explanation Stability": ("Explanation stability",
                                      "Top-10 SHAP feature overlap across retraining."),
        }
        for col, (_, r) in zip(cols, side_profile.iterrows()):
            label, note = notes.get(r["condition"], (r["condition"], r.get("metric", "")))
            col.metric(label, f"{float(r['score']):.4f}")
            col.markdown(f'<p class="sa-note">{note}</p>', unsafe_allow_html=True)

    if per_class is not None:
        st.subheader("Per-class F1 by condition")
        st.write(
            "The core argument of the project sits in this table. A failure "
            "confined to small classes is invisible in aggregate accuracy and "
            "obvious here."
        )
        shown = per_class.drop(columns=[c for c in per_class.columns if c == "Distribution-Shift"])
        shown = shown.rename(columns={"class": "Class"})
        num_cols = [c for c in shown.columns if c != "Class"]
        st.dataframe(
            shown.style.format("{:.3f}", subset=num_cols, na_rep="–")
            .background_gradient(cmap="RdYlGn", vmin=0, vmax=1, subset=num_cols),
            use_container_width=True, hide_index=True, height=565)
        st.caption("Distribution-shift per-class scores are omitted here: on this "
                   "dataset no attack class appears on both sides of the temporal split.")

# ----------------------------------------------------------------------
# Dataset audit
# ----------------------------------------------------------------------
with tabs[1]:
    st.subheader("Dataset and protocol audit")
    st.write("Screened before any score from the detector is trusted.")
    a = manifest.get("audit", {})
    dup, deg = a.get("duplicates", {}), a.get("degenerate", {})
    overlap = a.get("train_test_overlap") or {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flows audited", f"{dup.get('rows', 0):,}")
    # delta_color="inverse": an increase here is bad, so it shows red.
    c2.metric("Exact duplicates", f"{dup.get('exact_duplicates', 0):,}",
              f"{dup.get('exact_duplicate_pct', 0)}% of flows", delta_color="inverse")
    c3.metric("Test flows also in training", f"{overlap.get('rows_also_in_train', 0):,}",
              f"{overlap.get('overlap_pct', 0)}% of test set", delta_color="inverse")
    c4.metric("Label-conflicting flows", f"{dup.get('label_conflicting_rows', 0):,}",
              f"{dup.get('label_conflicting_groups', 0):,} groups", delta_color="inverse")

    if dup.get("label_conflicting_rows"):
        st.error(
            f"**{dup['label_conflicting_rows']:,} flows** have identical features but "
            f"disagreeing labels, across {dup['label_conflicting_groups']:,} groups. "
            "These put an irreducible error floor under every model trained on this data."
        )
    if dup.get("near_duplicates"):
        st.warning(f"Counting near-duplicates (values equal to 2 decimal places) as well, "
                   f"{dup['near_duplicates']:,} flows ({dup['near_duplicate_pct']}%) repeat "
                   "another flow.")

    left, right = st.columns(2)
    with left:
        st.markdown("##### Cleaning")
        if clean:
            st.dataframe(pd.DataFrame({
                "Step": ["Rows read", "Infinite values replaced", "Rows dropped (missing)",
                         "Rows kept", "All-zero rows remaining"],
                "Count": [f"{clean.get('rows_in', 0):,}", f"{clean.get('infinite_values', 0):,}",
                          f"{clean.get('rows_dropped_na', 0):,}", f"{clean.get('rows_out', 0):,}",
                          f"{deg.get('all_zero_rows', 0):,}"],
            }), use_container_width=True, hide_index=True)
    with right:
        st.markdown("##### Identifier columns")
        dropped = manifest.get("identifier_columns_dropped", [])
        if dropped:
            st.success(f"Removed before training: {', '.join(dropped)}")
        else:
            st.info("No identifier columns were present in this data.")
        st.markdown('<p class="sa-note">Identifiers such as IP addresses let a model '
                    'memorise which hosts attacked instead of learning what attacks '
                    'look like.</p>', unsafe_allow_html=True)

    support = load_csv("class_support.csv")
    if support is not None:
        st.markdown("##### Per-class support")
        small = support[~support["reliable_per_class_metric"]]
        if len(small):
            st.warning(
                "Classes with fewer than 100 flows: "
                + ", ".join(f"{r['class']} ({int(r['count'])})" for _, r in small.iterrows())
                + ". Per-class metrics on these rest on very few samples."
            )
        sup = (support.sort_values("count", ascending=False)
               .rename(columns={"class": "Class", "count": "Flows",
                                "pct_of_dataset": "Share of dataset (%)",
                                "reliable_per_class_metric": "≥ 100 flows"}))
        st.dataframe(sup.style.format({"Flows": "{:,}", "Share of dataset (%)": "{:.4f}"}),
                     use_container_width=True, hide_index=True, height=565)

    leak = load_csv("leakage_screen.csv")
    if leak is not None:
        st.markdown("##### Leakage screen")
        n_flag = int(leak["suspicious"].sum())
        top = float(leak["solo_balanced_accuracy"].max())
        if n_flag:
            st.error(f"{n_flag} feature(s) predict the label suspiciously well on their own. "
                     "Inspect them before trusting any score.")
        else:
            st.success(f"No feature flagged. The strongest single feature reaches a "
                       f"balanced accuracy of only {top:.3f} on its own.")
        st.caption("A single feature that predicts the label almost perfectly on its own "
                   "is usually an identifier in disguise or a capture artefact. This is a "
                   "screen producing candidates for inspection, not a proof.")
        st.dataframe(leak.head(10).rename(columns={
            "feature": "Feature", "solo_balanced_accuracy": "Balanced accuracy on its own",
            "suspicious": "Flagged"}), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# Model evaluation
# ----------------------------------------------------------------------
with tabs[2]:
    st.subheader("Model evaluation")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Reference model", manifest.get("reference_model", "-"))
        if main_profile is not None and len(main_profile):
            st.metric("Conventional macro-F1", f"{float(main_profile.iloc[0]['score']):.4f}")
    with c2:
        st.info("Selected on **macro-F1, not accuracy**. On a dataset that is about 80% "
                "benign, accuracy would pick whichever model is best at the majority "
                "class, which is exactly the failure this project exists to expose.")

    if per_class is not None and "Conventional Benchmark" in per_class.columns:
        st.markdown("##### Conventional per-class F1")
        pc = per_class[["class", "Conventional Benchmark"]].dropna().rename(
            columns={"class": "Class", "Conventional Benchmark": "F1"})
        pc["Status"] = pc["F1"].apply(lambda v: "Below 0.90" if v < 0.9 else "0.90 or above")
        chart = alt.Chart(pc).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Class:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False, labelFontSize=12)),
            x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1]), title="F1"),
            color=alt.Color("Status:N", scale=alt.Scale(domain=["0.90 or above", "Below 0.90"],
                                                         range=[GREEN, RED]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Class", alt.Tooltip("F1:Q", format=".3f")],
        ).properties(height=36 * len(pc) + 20)
        st.altair_chart(chart, use_container_width=True)
        st.caption("Red classes are where the headline accuracy hides real failures.")

    st.markdown("##### Run settings")
    rows = [("Random seed", manifest.get("seed")),
            ("Features used", manifest.get("n_features")),
            ("ECE bins", manifest.get("ece_bins")),
            ("Runtime", f"{manifest['runtime_seconds'] / 60:.0f} min" if "runtime_seconds" in manifest else None)]
    st.dataframe(pd.DataFrame([(k, str(v)) for k, v in rows if v is not None],
                              columns=["Setting", "Value"]),
                 use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# Robustness
# ----------------------------------------------------------------------
with tabs[3]:
    st.subheader("Adversarial robustness")
    sweep = load_csv("adversarial_sweep.csv")
    if sweep is not None and len(sweep):
        base_row, last_row = sweep.iloc[0], sweep.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Macro-F1, no perturbation", f"{base_row['macro_f1']:.4f}")
        c2.metric(f"Macro-F1 at ε = {last_row['magnitude']:g} σ", f"{last_row['macro_f1']:.4f}",
                  f"{last_row['macro_f1'] - base_row['macro_f1']:.4f}", delta_color="normal")
        c3.metric(f"Attacks evading at ε = {last_row['magnitude']:g} σ",
                  pct(last_row["evasion_rate"]),
                  f"from {pct(base_row['evasion_rate'])}", delta_color="inverse")

    show_figure("figure2_adversarial.png",
                "Detection F1 and evasion rate under constrained perturbation")
    if sweep is not None:
        cols = {"magnitude": "ε (std. dev.)", "macro_f1": "Macro-F1",
                "weighted_f1": "Weighted F1", "evasion_rate": "Evasion rate"}
        show = sweep[[c for c in cols if c in sweep.columns]].rename(columns=cols)
        st.dataframe(show.style.format({"ε (std. dev.)": "{:g}", "Macro-F1": "{:.4f}",
                                        "Weighted F1": "{:.4f}", "Evasion rate": "{:.4f}"}),
                     use_container_width=True, hide_index=True, height=35 * (len(show) + 1) + 3)
        st.caption(
            "Only attacker-controllable features (timing, sizes, rates) are perturbed, "
            "toward the benign centroid. Weighted F1 falls far less than macro-F1 "
            "because the benign majority is untouched."
        )

    st.subheader("Confidence calibration")
    cal = manifest.get("calibration", {})
    left, right = st.columns([3, 2])
    with left:
        show_figure("figure3_calibration.png", "Reliability diagram")
    with right:
        if cal.get("conventional"):
            c = cal["conventional"]
            st.markdown(f"**Conventional evaluation** ({c['n_bins']} bins)")
            a1, a2 = st.columns(2)
            a1.metric("ECE", f"{c['ece']:.4f}")
            a2.metric("MCE", f"{c['mce']:.4f}")
            if cal.get("shifted"):
                s = cal["shifted"]
                st.markdown("**Under temporal shift**")
                b1, b2 = st.columns(2)
                b1.metric("ECE", f"{s['ece']:.4f}", f"+{s['ece'] - c['ece']:.4f}",
                          delta_color="inverse")
                b2.metric("MCE", f"{s['mce']:.4f}", f"+{s['mce'] - c['mce']:.4f}",
                          delta_color="inverse")
            if c.get("overconfident"):
                st.warning("The model is overconfident: mean confidence exceeds accuracy. "
                           "This is the operationally dangerous direction.")
            st.caption("ECE is the average gap between confidence and accuracy; MCE "
                       "is the worst bin. A low ECE with a high MCE means most "
                       "predictions are calibrated but some confidence bands are not.")

# ----------------------------------------------------------------------
# Explainability
# ----------------------------------------------------------------------
with tabs[4]:
    st.subheader("Explainability")
    left, right = st.columns([3, 2])
    with left:
        show_figure("figure4_shap.png", "Mean absolute SHAP value per feature")
    with right:
        ranking = load_csv("shap_ranking.csv")
        if ranking is not None:
            st.markdown("##### Top features")
            st.dataframe(ranking.head(10)[["rank", "feature", "mean_abs_shap"]].rename(
                columns={"rank": "Rank", "feature": "Feature", "mean_abs_shap": "Mean |SHAP|"})
                .style.format({"Mean |SHAP|": "{:.3f}"}),
                use_container_width=True, hide_index=True)
        st.caption("SHAP is a per-prediction attribution. This view averages |SHAP| "
                   "across many predictions. Init_Win_bytes_forward, min_seg_size_forward "
                   "and Fwd Header Length were previously linked to flow-construction "
                   "artefacts in CIC-IDS2017 (Engelen et al., 2021).")

    st.markdown("##### Explanation stability")
    stab = manifest.get("stability")
    if stab:
        c1, c2 = st.columns(2)
        c1.metric(f"Mean top-{config.STABILITY_TOP_K} overlap",
                  f"{stab['mean_top_k_overlap']:.3f}")
        c2.metric("Mean Spearman correlation", f"{stab['mean_spearman']:.3f}")
        st.caption(
            "Measured by retraining on resampled data and comparing feature "
            "rankings. An explanation that reorders freely gives an analyst "
            "nothing to act on, even when the prediction is correct."
        )
    else:
        st.info("Explanation stability was not computed in this run (SHAP was skipped). "
                "Run `python run_pipeline.py` without `--skip-shap` to include it.")
