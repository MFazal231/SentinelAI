#!/usr/bin/env python3
"""
SentinelAI - full pipeline.

    python run_pipeline.py                 # run on data/raw/*.csv
    python run_pipeline.py --sample 200000 # subsample rows (useful while iterating)
    python run_pipeline.py --skip-shap     # skip the slowest stage

Writes figures to outputs/figures/ and tables to outputs/tables/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

import config
from src import data as data_mod, audit as audit_mod, baseline, stress, trust, figures

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def banner(text):
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser(description="Run the SentinelAI pipeline.")
    ap.add_argument("--sample", type=int, default=None,
                    help="Randomly subsample this many rows before running.")
    ap.add_argument("--skip-shap", action="store_true",
                    help="Skip SHAP attribution and the stability analysis.")
    ap.add_argument("--data-dir", type=str, default=None,
                    help="Directory of CSVs (default: data/raw).")
    args = ap.parse_args()

    np.random.seed(config.RANDOM_SEED)
    started = time.time()
    manifest = {"seed": config.RANDOM_SEED, "ece_bins": config.ECE_BINS}

    # ------------------------------------------------------------------
    banner("STAGE 1  Load and prepare")
    path = None if args.data_dir is None else __import__("pathlib").Path(args.data_dir)
    try:
        df = data_mod.load_raw(path)
    except FileNotFoundError as e:
        print(f"\n  {e}\n")
        print("  To try the pipeline without the real dataset first:")
        print("      python make_synthetic.py && python run_pipeline.py --data-dir data/synthetic\n")
        sys.exit(1)

    if args.sample and args.sample < len(df):
        df = df.sample(n=args.sample, random_state=config.RANDOM_SEED).reset_index(drop=True)
        print(f"  subsampled to {len(df):,} rows")

    df, clean_stats = data_mod.clean(df)
    X, y, day, meta = data_mod.prepare(df)
    manifest["clean"] = {k: v for k, v in clean_stats.items() if k != "constant_columns_dropped"}
    manifest["n_features"] = meta["n_features"]
    manifest["identifier_columns_dropped"] = meta["identifier_columns_dropped"]

    print(f"\n  classes: {y.nunique()}")
    print(f"  benign share: {100 * (y == config.BENIGN_LABEL).mean():.1f}%")

    # ------------------------------------------------------------------
    banner("STAGE 2  Baseline detector")
    stratify = y if y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=stratify)
    print(f"  train {len(X_tr):,} rows   test {len(X_te):,} rows\n")
    reference = baseline.train_and_select(X_tr, y_tr, X_te, y_te)
    manifest["reference_model"] = reference["best_name"]

    # ------------------------------------------------------------------
    banner("STAGE 3  Dataset and protocol audit")
    audit = audit_mod.run_audit(X, y, X_tr, X_te, meta)
    audit["class_support"].to_csv(config.TABLES / "class_support.csv", index=False)
    audit["leakage_screen"].to_csv(config.TABLES / "leakage_screen.csv", index=False)
    manifest["audit"] = {"duplicates": audit["duplicates"],
                         "degenerate": audit["degenerate"],
                         "train_test_overlap": audit["train_test_overlap"]}

    # ------------------------------------------------------------------
    banner("STAGE 4  Red-team stress testing")
    stressed = stress.run_all(X, y, day, reference)
    results = stressed["results"]
    extra = stressed["extra"]
    extra["adversarial_sweep"].to_csv(config.TABLES / "adversarial_sweep.csv", index=False)
    extra["adversarial_sweep_by_seed"].to_csv(
        config.TABLES / "adversarial_sweep_by_seed.csv", index=False)

    # ------------------------------------------------------------------
    banner("STAGE 5  Trust checks")
    print("\n  calibration (conventional evaluation)")
    cal_conv = trust.calibration_report(
        reference["model"], reference["encoder"], X_te, y_te, "conventional")
    print(f"    ECE {cal_conv['ece']:.4f}   MCE {cal_conv['mce']:.4f}   "
          f"({cal_conv['n_bins']} bins)")
    print(f"    mean confidence {cal_conv['mean_confidence']:.4f} vs "
          f"accuracy {cal_conv['overall_accuracy']:.4f}"
          f"{'   -> OVERCONFIDENT' if cal_conv['overconfident'] else ''}")

    cal_shift = None
    try:
        Xs_tr, Xs_te, ys_tr, ys_te = data_mod.temporal_split(X, y, day)
        from sklearn.preprocessing import LabelEncoder
        # Training classes only -- see the note in stress.run_all; a temporal
        # split leaves classes out of the earlier days.
        enc_s = LabelEncoder().fit(ys_tr.astype(str))
        proto = baseline.build_models()[reference["best_name"]]
        m_s = baseline.fit(clone(proto), Xs_tr, ys_tr, enc_s)
        print("\n  calibration (distribution-shift evaluation)")
        cal_shift = trust.calibration_report(m_s, enc_s, Xs_te, ys_te, "shifted")
        print(f"    ECE {cal_shift['ece']:.4f}   MCE {cal_shift['mce']:.4f}")
        if cal_shift["ece"] > cal_conv["ece"]:
            print("    ^ calibration degrades under shift: the confidence score is")
            print("      least trustworthy exactly when the traffic is least familiar.")
    except ValueError as e:
        print(f"  shifted calibration skipped: {e}")

    manifest["calibration"] = {
        "conventional": {k: cal_conv[k] for k in ("ece", "mce", "n_bins", "overconfident")},
        "shifted": ({k: cal_shift[k] for k in ("ece", "mce")} if cal_shift else None),
    }

    ranking, stability = None, None
    if not args.skip_shap:
        print("\n  SHAP attribution")
        try:
            ranking = trust.shap_ranking(reference["model"], X_te)
            ranking.to_csv(config.TABLES / "shap_ranking.csv", index=False)
            print(f"    top features: {', '.join(ranking['feature'].head(5))}")

            print("\n  explanation stability (retraining on resampled data)")
            proto = baseline.build_models()[reference["best_name"]]
            stability = trust.explanation_stability(proto, X_tr, y_tr, X_te)
            manifest["stability"] = {
                "mean_top_k_overlap": stability["mean_top_k_overlap"],
                "mean_spearman": stability["mean_spearman"],
            }
        except Exception as e:
            print(f"    SHAP stage failed: {type(e).__name__}: {e}")
            print("    continuing without it; rerun with --skip-shap to silence this.")
    else:
        print("\n  SHAP stages skipped (--skip-shap)")

    # ------------------------------------------------------------------
    banner("STAGE 6  Reliability profile and figures")
    profile = figures.build_profile(results, cal_conv, stability)
    profile.to_csv(config.TABLES / "reliability_profile.csv", index=False)

    print("\n  reliability profile")
    print("  " + "-" * 62)
    for _, r in profile.iterrows():
        bar = "#" * int(round(40 * max(r["score"], 0)))
        print(f"  {r['condition']:<28}{r['score']:>7.4f}  {bar}")
    print("  " + "-" * 62)

    base = profile.iloc[0]["score"]
    worst = profile["score"].min()
    print(f"\n  benchmark-to-worst-case gap: {base - worst:.4f} "
          f"({100 * (base - worst) / max(base, 1e-9):.1f}% relative drop)")

    per_class = figures.per_class_table(results)
    if len(per_class):
        per_class.to_csv(config.TABLES / "per_class_f1.csv", index=False)
        print("\n  per-class F1 by condition (first 12 classes)")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(per_class.head(12).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n  figures")
    figures.figure_adversarial(extra["adversarial_sweep"])
    figures.figure_calibration(cal_conv, cal_shift)
    if ranking is not None:
        figures.figure_shap(ranking)
    figures.figure_profile(profile)

    # ------------------------------------------------------------------
    manifest["runtime_seconds"] = round(time.time() - started, 1)
    manifest["profile"] = profile.to_dict(orient="records")
    with open(config.TABLES / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    banner("DONE")
    print(f"  runtime {manifest['runtime_seconds']}s")
    print(f"  figures -> {config.FIGURES.relative_to(config.ROOT)}/")
    print(f"  tables  -> {config.TABLES.relative_to(config.ROOT)}/")
    is_synthetic = "synthetic" in str(args.data_dir or "").lower()
    if is_synthetic:
        print("\n  WARNING: this run used SYNTHETIC data. The numbers above are")
        print("  meaningless and must not appear in the paper. They only show")
        print("  that the pipeline works end to end.\n")
    else:
        print("\n  These numbers are measured on real data. They replace Figures 2-5")
        print("  in the paper, and Section VI's illustrative-results disclaimer")
        print("  comes out.\n")


if __name__ == "__main__":
    main()
