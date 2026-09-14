"""
Stage 3: dataset and evaluation-protocol audit.

Screens for the defect classes that prior work has documented in intrusion
detection benchmarks, before any score from the baseline detector is trusted:

  - duplicate and near-duplicate records          Tavallaee et al. (CISDA 2009)
  - degenerate / all-empty flows                  Rosay et al. (ICISSP 2022)
  - train/test overlap                            Arp et al. (USENIX Sec 2022)
  - per-class support                             Engelen et al. (IEEE SPW 2021)

The audit is reported as a table alongside the detector's results rather than
as a preliminary the reader is asked to take on faith.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _row_hashes(X: pd.DataFrame, decimals: int | None = None) -> pd.Series:
    """Hash each row so duplicates can be found without pairwise comparison.

    With `decimals` set, values are rounded first, which turns the exact-match
    test into a near-match test. Full pairwise comparison is not an option at
    2.8 million rows.
    """
    frame = X.round(decimals) if decimals is not None else X
    return pd.util.hash_pandas_object(frame, index=False)


def duplicate_report(X: pd.DataFrame, y: pd.Series, near_decimals: int = 2) -> dict:
    """Count exact and near-duplicate rows, and how many are label-inconsistent.

    A duplicate carrying two different labels is worse than a plain duplicate:
    it puts an irreducible error floor under every model trained on the data.
    """
    exact = _row_hashes(X)
    near = _row_hashes(X, decimals=near_decimals)

    n_exact_dup = int(exact.duplicated().sum())
    n_near_dup = int(near.duplicated().sum())

    # Groups of identical feature vectors that disagree on the label.
    grouped = pd.DataFrame({"h": exact.to_numpy(), "y": y.to_numpy()})
    per_hash_labels = grouped.groupby("h")["y"].nunique()
    conflicting_hashes = per_hash_labels[per_hash_labels > 1]
    n_conflicting_rows = int(grouped["h"].isin(conflicting_hashes.index).sum())

    return {
        "rows": len(X),
        "exact_duplicates": n_exact_dup,
        "exact_duplicate_pct": round(100 * n_exact_dup / max(len(X), 1), 2),
        "near_duplicates": n_near_dup,
        "near_duplicate_pct": round(100 * n_near_dup / max(len(X), 1), 2),
        "label_conflicting_rows": n_conflicting_rows,
        "label_conflicting_groups": int(len(conflicting_hashes)),
    }


def train_test_overlap(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    """Count test rows that appear identically in the training set.

    This is the most direct form of leakage: any model that memorises will be
    rewarded for it, and the reported score stops being an estimate of
    generalisation.
    """
    train_h = set(_row_hashes(X_train).tolist())
    test_h = _row_hashes(X_test)
    overlap = int(test_h.isin(train_h).sum())
    return {
        "test_rows": len(X_test),
        "rows_also_in_train": overlap,
        "overlap_pct": round(100 * overlap / max(len(X_test), 1), 2),
    }


def degenerate_rows(X: pd.DataFrame) -> dict:
    """Count rows that are entirely zero, and rows that are near-empty.

    Rosay et al. found roughly 280,000 all-empty records in CIC-IDS2017. A row
    with no signal in it cannot support a label of any kind.
    """
    arr = X.to_numpy(dtype="float64", na_value=0.0)
    all_zero = int((arr == 0).all(axis=1).sum())
    mostly_zero = int((np.mean(arr == 0, axis=1) > 0.9).sum())
    return {
        "all_zero_rows": all_zero,
        "over_90pct_zero_rows": mostly_zero,
        "all_zero_pct": round(100 * all_zero / max(len(X), 1), 2),
    }


def class_support(y: pd.Series) -> pd.DataFrame:
    """Per-class row counts and shares, smallest class first.

    Classes with a handful of rows cannot support a trustworthy per-class
    metric, and saying so before quoting one is the difference between a
    caveat and a mistake.
    """
    counts = y.value_counts()
    out = pd.DataFrame({
        "class": counts.index,
        "count": counts.to_numpy(),
        "pct_of_dataset": (100 * counts / len(y)).round(4).to_numpy(),
    })
    out["reliable_per_class_metric"] = out["count"] >= 100
    return out.sort_values("count").reset_index(drop=True)


def identifier_leakage_check(X: pd.DataFrame, y: pd.Series,
                             sample: int = 200_000) -> pd.DataFrame:
    """Flag features that separate classes suspiciously well on their own.

    A single feature that alone predicts the label almost perfectly is usually
    an identifier in disguise or a capture artefact rather than a genuine
    behavioural signal. This is a screen, not a proof: it produces candidates
    for a human to inspect.
    """
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import balanced_accuracy_score

    rng = np.random.default_rng(config.RANDOM_SEED)
    if len(X) > sample:
        idx = rng.choice(len(X), size=sample, replace=False)
        Xs, ys = X.iloc[idx], y.iloc[idx]
    else:
        Xs, ys = X, y

    rows = []
    for col in Xs.columns:
        stump = DecisionTreeClassifier(max_depth=2, random_state=config.RANDOM_SEED)
        stump.fit(Xs[[col]], ys)
        score = balanced_accuracy_score(ys, stump.predict(Xs[[col]]))
        rows.append({"feature": col, "solo_balanced_accuracy": round(float(score), 4)})

    out = pd.DataFrame(rows).sort_values("solo_balanced_accuracy", ascending=False)
    out["suspicious"] = out["solo_balanced_accuracy"] > 0.80
    return out.reset_index(drop=True)


def run_audit(X, y, X_train=None, X_test=None, meta=None, verbose=True) -> dict:
    """Run every audit check and return the collected results."""
    if verbose:
        print("\n  [1/5] duplicate detection")
    dup = duplicate_report(X, y)

    if verbose:
        print("  [2/5] degenerate rows")
    deg = degenerate_rows(X)

    if verbose:
        print("  [3/5] per-class support")
    support = class_support(y)

    overlap = None
    if X_train is not None and X_test is not None:
        if verbose:
            print("  [4/5] train/test overlap")
        overlap = train_test_overlap(X_train, X_test)
    elif verbose:
        print("  [4/5] train/test overlap ... skipped (no split supplied)")

    if verbose:
        print("  [5/5] identifier-leakage screen")
    leak = identifier_leakage_check(X, y)

    result = {
        "duplicates": dup,
        "degenerate": deg,
        "class_support": support,
        "train_test_overlap": overlap,
        "leakage_screen": leak,
        "identifier_columns_dropped": (meta or {}).get("identifier_columns_dropped", []),
    }

    if verbose:
        print()
        summarise(result)
    return result


def summarise(audit: dict) -> None:
    """Print the audit as the table it is meant to be read as."""
    d, g = audit["duplicates"], audit["degenerate"]
    print("  " + "-" * 62)
    print(f"  {'AUDIT RESULT':<42}{'VALUE':>20}")
    print("  " + "-" * 62)
    print(f"  {'Rows audited':<42}{d['rows']:>20,}")
    print(f"  {'Exact duplicate rows':<42}{d['exact_duplicates']:>13,} ({d['exact_duplicate_pct']}%)")
    print(f"  {'Near-duplicate rows (2dp)':<42}{d['near_duplicates']:>13,} ({d['near_duplicate_pct']}%)")
    print(f"  {'Rows with conflicting labels':<42}{d['label_conflicting_rows']:>20,}")
    print(f"  {'All-zero rows':<42}{g['all_zero_rows']:>13,} ({g['all_zero_pct']}%)")
    if audit["train_test_overlap"]:
        o = audit["train_test_overlap"]
        print(f"  {'Test rows also present in train':<42}{o['rows_also_in_train']:>13,} ({o['overlap_pct']}%)")
    dropped = audit["identifier_columns_dropped"]
    print(f"  {'Identifier columns removed':<42}{len(dropped):>20}")
    susp = audit["leakage_screen"]
    n_susp = int(susp["suspicious"].sum())
    print(f"  {'Features flagged by leakage screen':<42}{n_susp:>20}")
    print("  " + "-" * 62)

    small = audit["class_support"]
    small = small[~small["reliable_per_class_metric"]]
    if len(small):
        print("\n  Classes too small for a reliable per-class metric (<100 rows):")
        for _, r in small.iterrows():
            print(f"    {r['class']:<38}{int(r['count']):>8,} rows")

    if n_susp:
        print("\n  Features flagged by the leakage screen (inspect these):")
        for _, r in susp[susp["suspicious"]].head(8).iterrows():
            print(f"    {r['feature']:<38}solo bal-acc {r['solo_balanced_accuracy']:.3f}")
