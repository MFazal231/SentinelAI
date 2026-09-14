"""
Stage 6: figures and the consolidated reliability profile.

Regenerates Figures 2 to 5 from measured results, using the same layout as the
placeholder versions currently in the paper so the outputs drop straight in.

The captions produced here deliberately do not carry the word "illustrative".
These are measured.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

PINK = "#B5296B"
TEAL = "#1F7A8C"
BLUE = "#2166AC"
RED = "#B2182B"
GREY = "#5A6875"

PROFILE_COLORS = {
    "Conventional Benchmark": "#4A9D5F",
    "Leakage-Aware Evaluation": "#7FB069",
    "Distribution-Shift": "#E88B26",
    "Unfamiliar-Attack": "#D9553B",
    "Adversarial Robustness": "#C0392B",
    "Confidence Calibration": "#7D3C98",
    "Explanation Stability": "#4A5D6B",
}


def _save(fig, name, verbose=True):
    path = config.FIGURES / name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if verbose:
        print(f"    wrote {path.relative_to(config.ROOT)}")
    return path


# ----------------------------------------------------------------------
# Figure 2 - adversarial degradation
# ----------------------------------------------------------------------
def figure_adversarial(sweep: pd.DataFrame, verbose=True):
    fig, ax1 = plt.subplots(figsize=(7.2, 4.3), dpi=220)

    ax1.plot(sweep["magnitude"], 100 * sweep["macro_f1"], "o-",
             color=PINK, linewidth=2, markersize=5,
             label="Detection macro-F1 under perturbation")
    if "macro_f1_std" in sweep.columns:
        lo = 100 * (sweep["macro_f1"] - sweep["macro_f1_std"]).clip(lower=0)
        hi = 100 * (sweep["macro_f1"] + sweep["macro_f1_std"]).clip(upper=1)
        ax1.fill_between(sweep["magnitude"], lo, hi, color=PINK, alpha=0.15, linewidth=0)
    ax1.set_xlabel("Perturbation magnitude (fraction of feature std. dev.)", fontsize=10)
    ax1.set_ylabel("Detection macro-F1 (%)", color=PINK, fontsize=10)
    ax1.tick_params(axis="y", labelcolor=PINK)
    ax1.set_ylim(0, 105)
    ax1.grid(alpha=0.3, linewidth=0.6)

    ax2 = ax1.twinx()
    ax2.plot(sweep["magnitude"], 100 * sweep["evasion_rate"], "s--",
             color=TEAL, linewidth=2, markersize=5, label="Attack evasion rate")
    if "evasion_rate_std" in sweep.columns:
        lo = 100 * (sweep["evasion_rate"] - sweep["evasion_rate_std"]).clip(lower=0)
        hi = 100 * (sweep["evasion_rate"] + sweep["evasion_rate_std"]).clip(upper=1)
        ax2.fill_between(sweep["magnitude"], lo, hi, color=TEAL, alpha=0.15, linewidth=0)
    ax2.set_ylabel("Evasion rate (%)", color=TEAL, fontsize=10)
    ax2.tick_params(axis="y", labelcolor=TEAL)
    ax2.set_ylim(0, 105)

    title = "Adversarial Robustness under Constrained Feature Perturbation\n"
    if "n_seeds" in sweep.columns:
        title += f"(measured on the reference model, mean of {int(sweep['n_seeds'].iloc[0])} seeds, band = 1 s.d.)"
    else:
        title += "(measured on the reference model)"
    ax1.set_title(title, fontsize=11, pad=12)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8.5,
               bbox_to_anchor=(0.02, 0.18), framealpha=0.95)

    return _save(fig, "figure2_adversarial.png", verbose)


# ----------------------------------------------------------------------
# Figure 3 - calibration reliability diagram
# ----------------------------------------------------------------------
def figure_calibration(cal_conventional: dict, cal_shifted: dict | None, verbose=True):
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=220)

    ax.plot([0, 1], [0, 1], "--", color=GREY, linewidth=1.2,
            label="Perfect calibration")

    b = cal_conventional["bins"]
    b = b[b["count"] > 0]
    ax.plot(b["mean_confidence"], b["accuracy"], "o-", color=BLUE, linewidth=2,
            markersize=5,
            label=f"Conventional evaluation (ECE = {cal_conventional['ece']:.3f})")

    if cal_shifted is not None:
        bs = cal_shifted["bins"]
        bs = bs[bs["count"] > 0]
        ax.plot(bs["mean_confidence"], bs["accuracy"], "D-", color=RED, linewidth=2,
                markersize=5,
                label=f"Distribution-shift evaluation (ECE = {cal_shifted['ece']:.3f})")

    ax.set_xlabel("Predicted confidence", fontsize=10)
    ax.set_ylabel("Observed accuracy", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.set_title(f"Confidence Calibration (Reliability Diagram)\n"
                 f"{cal_conventional['n_bins']} equal-width bins",
                 fontsize=11, pad=12)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

    return _save(fig, "figure3_calibration.png", verbose)


# ----------------------------------------------------------------------
# Figure 4 - SHAP attribution
# ----------------------------------------------------------------------
def figure_shap(ranking: pd.DataFrame, top_n=10, verbose=True):
    top = ranking.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=220)
    ax.barh(top["feature"], top["mean_abs_shap"], color="#14796B",
            edgecolor="white", height=0.72)
    ax.set_xlabel("Mean |SHAP value|  (impact on model output)", fontsize=10)
    ax.set_title("SHAP Feature-Attribution Summary\n"
                 "(measured on the reference model)", fontsize=11, pad=12)
    ax.grid(axis="x", alpha=0.3, linewidth=0.6)
    ax.tick_params(axis="y", labelsize=8.5)

    return _save(fig, "figure4_shap.png", verbose)


# ----------------------------------------------------------------------
# Figure 5 - consolidated reliability profile
# ----------------------------------------------------------------------
def figure_profile(profile: pd.DataFrame, verbose=True):
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=220)

    values = 100 * profile["score"]
    colors = [PROFILE_COLORS.get(c, GREY) for c in profile["condition"]]
    bars = ax.bar(range(len(profile)), values, color=colors,
                  edgecolor="white", width=0.72)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Wrap on hyphens as well as spaces: "Distribution-Shift" is a single token
    # to str.replace(" ") and would otherwise run into its neighbour.
    labels = [c.replace(" ", "\n").replace("-", "-\n") for c in profile["condition"]]
    ax.set_xticks(range(len(profile)))
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Detector performance (macro-F1, %)", fontsize=10)
    ax.set_ylim(0, max(105, values.max() * 1.12))
    ax.grid(axis="y", alpha=0.3, linewidth=0.6)
    ax.axhline(values.iloc[0], color=GREY, linestyle=":", linewidth=1,
               label="Conventional benchmark reference")
    ax.set_title("SentinelAI Reliability Profile across Evaluation Conditions",
                 fontsize=11, pad=12)
    ax.legend(fontsize=8, loc="lower left")

    return _save(fig, "figure5_profile.png", verbose)


# ----------------------------------------------------------------------
# Profile assembly
# ----------------------------------------------------------------------
def build_profile(results: dict, calibration: dict | None = None,
                  stability: dict | None = None) -> pd.DataFrame:
    """Assemble the reliability profile, one row per condition.

    Macro-F1 is the comparison metric throughout, not accuracy. On a dataset
    that is mostly benign, accuracy is a report on the majority class and would
    make the profile flat regardless of what happens to the attack classes.
    """
    rows = []
    for cond in config.CONDITIONS:
        if cond in results:
            rows.append({"condition": cond, "score": results[cond]["macro_f1"],
                         "metric": "macro-F1"})

    if calibration is not None and np.isfinite(calibration.get("ece", np.nan)):
        # Expressed as 1 - ECE so it sits on the same "higher is better" axis.
        rows.append({"condition": "Confidence Calibration",
                     "score": 1.0 - calibration["ece"], "metric": "1 - ECE"})

    if stability is not None and np.isfinite(stability.get("mean_top_k_overlap", np.nan)):
        rows.append({"condition": "Explanation Stability",
                     "score": stability["mean_top_k_overlap"],
                     "metric": f"top-{config.STABILITY_TOP_K} overlap"})

    return pd.DataFrame(rows)


def per_class_table(results: dict) -> pd.DataFrame:
    """Per-class F1 for every condition, side by side.

    This table is the project's core argument in one object: it is where a
    failure invisible to aggregate accuracy becomes visible.
    """
    frames = []
    for cond, res in results.items():
        pc = res.get("per_class")
        if pc is None or len(pc) == 0:
            continue
        frames.append(pc[["class", "f1-score"]].rename(columns={"f1-score": cond}))
    if not frames:
        return pd.DataFrame()

    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="class", how="outer")
    return out.sort_values("class").reset_index(drop=True)
