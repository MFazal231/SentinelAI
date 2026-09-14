"""
Stage 5: trust checks.

Two properties of the reference model that accuracy does not capture.

Calibration
    Whether a stated confidence of 0.9 corresponds to being right about nine
    times in ten. A model can be 99% accurate and badly calibrated: if it says
    0.99 on everything, including what it gets wrong, an analyst triaging alerts
    by score has nothing to triage on.

    Measured with Expected Calibration Error in the equal-width binned form of
    Guo et al. (ICML 2017), originally introduced by Naeini et al. (AAAI 2015).
    Maximum Calibration Error is reported alongside it, because for a security
    detector the worst-behaved confidence band matters more than the average one.

Explanation stability
    Whether SHAP attributions survive retraining on resampled data. An
    explanation that reorders freely gives an analyst nothing to act on even when
    the prediction it accompanies is correct, and a model leaning on capture
    artefacts rather than behaviour shows it here before it shows anywhere in
    its accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder

import config


# ----------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------
def confidence_and_correctness(model, encoder, X, y):
    """Top-class confidence and whether that prediction was right."""
    proba = model.predict_proba(X)
    conf = proba.max(axis=1)
    pred = encoder.inverse_transform(proba.argmax(axis=1))
    correct = (np.asarray(pred) == np.asarray(y)).astype(float)
    return conf, correct


def calibration_bins(conf, correct, n_bins=None) -> pd.DataFrame:
    """Bin predictions by confidence and compare accuracy to confidence.

    Equal-width bins over (0, 1], matching the ECE definition being used. Empty
    bins are retained with NaN so the reliability diagram does not silently
    interpolate across a confidence range the model never produced.
    """
    n_bins = n_bins or config.ECE_BINS
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        rows.append({
            "bin": b,
            "lower": edges[b],
            "upper": edges[b + 1],
            "midpoint": (edges[b] + edges[b + 1]) / 2,
            "count": n,
            "mean_confidence": float(conf[m].mean()) if n else np.nan,
            "accuracy": float(correct[m].mean()) if n else np.nan,
        })
    return pd.DataFrame(rows)


def expected_calibration_error(conf, correct, n_bins=None) -> dict:
    """ECE and MCE.

        ECE = sum_m (|B_m| / n) * |acc(B_m) - conf(B_m)|
        MCE = max_m |acc(B_m) - conf(B_m)|

    ECE is sensitive to the bin count, so n_bins is returned with the value and
    must be quoted alongside it.
    """
    bins = calibration_bins(conf, correct, n_bins)
    filled = bins[bins["count"] > 0].copy()
    if filled.empty:
        return {"ece": float("nan"), "mce": float("nan"),
                "n_bins": n_bins or config.ECE_BINS, "bins": bins}

    gap = (filled["accuracy"] - filled["mean_confidence"]).abs()
    weight = filled["count"] / filled["count"].sum()
    return {
        "ece": float((weight * gap).sum()),
        "mce": float(gap.max()),
        "n_bins": n_bins or config.ECE_BINS,
        # Row-level mean, not the mean across bins. Averaging bin means would
        # weight a bin holding ten predictions the same as one holding ten
        # thousand, and could not be compared against overall accuracy.
        "mean_confidence": float(np.mean(conf)),
        "overall_accuracy": float(correct.mean()),
        "bins": bins,
    }


def calibration_report(model, encoder, X, y, label="") -> dict:
    conf, correct = confidence_and_correctness(model, encoder, X, y)
    out = expected_calibration_error(conf, correct)
    out["label"] = label
    # A model whose mean confidence exceeds its accuracy is overconfident,
    # which is the operationally dangerous direction.
    out["overconfident"] = bool(out["mean_confidence"] > out["overall_accuracy"])
    return out


# ----------------------------------------------------------------------
# SHAP attribution and stability
# ----------------------------------------------------------------------
def shap_ranking(model, X, sample_size=None, seed=None) -> pd.DataFrame:
    """Mean absolute SHAP value per feature.

    TreeSHAP is exact for tree ensembles, which is a large part of why this
    project uses tree models rather than a deep network: the attributions being
    tested for stability are themselves not approximations.

    Note this is a global view derived by averaging |SHAP| across many rows.
    SHAP itself is a per-prediction attribution.
    """
    import shap

    sample_size = sample_size or config.SHAP_SAMPLE_SIZE
    seed = seed or config.RANDOM_SEED
    rng = np.random.default_rng(seed)

    Xs = X.iloc[rng.choice(len(X), size=min(sample_size, len(X)), replace=False)]

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(Xs, check_additivity=False)

    # Multiclass SHAP output varies by model and library version: a list of
    # per-class arrays, (classes, rows, features), or (rows, features, classes).
    # Rather than guess the layout, locate the feature axis by size and average
    # |SHAP| over every other axis.
    if isinstance(values, list):
        arr = np.stack([np.asarray(v) for v in values], axis=-1)
    else:
        arr = np.asarray(values)

    n_features = Xs.shape[1]
    if arr.ndim == 1:
        mean_abs = np.abs(arr)
    else:
        candidates = [i for i, s in enumerate(arr.shape) if s == n_features]
        if not candidates:
            raise ValueError(
                f"No SHAP axis matches the feature count ({n_features}); "
                f"got array of shape {arr.shape}."
            )
        # Prefer axis 1 when several match (the (rows, features, classes) layout).
        feat_axis = 1 if 1 in candidates else candidates[-1]
        other_axes = tuple(i for i in range(arr.ndim) if i != feat_axis)
        mean_abs = np.abs(arr).mean(axis=other_axes)

    out = pd.DataFrame({"feature": list(Xs.columns), "mean_abs_shap": mean_abs})
    out = out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def rank_agreement(base: pd.DataFrame, other: pd.DataFrame, k=None) -> dict:
    """Compare two feature rankings.

    Overlap of the top-k answers the practical question (do the same features
    still matter), Spearman answers the stricter one (is the whole ordering
    preserved).
    """
    from scipy.stats import spearmanr

    k = k or config.STABILITY_TOP_K
    a, b = set(base["feature"].head(k)), set(other["feature"].head(k))
    overlap = len(a & b) / k

    merged = base[["feature", "rank"]].merge(
        other[["feature", "rank"]], on="feature", suffixes=("_a", "_b"))
    rho = float("nan")
    if len(merged) > 2:
        rho = float(spearmanr(merged["rank_a"], merged["rank_b"]).statistic)

    return {"top_k_overlap": float(overlap), "spearman": rho, "k": k}


def explanation_stability(proto_model, X_train, y_train, X_eval,
                          rounds=None, verbose=True) -> dict:
    """Retrain on resampled training data and compare SHAP rankings each time.

    Each round bootstraps the training set and refits with the same
    hyperparameters but a different seed, so any change in the ranking comes
    from sensitivity to the data rather than from a configuration difference.
    """
    rounds = rounds or config.STABILITY_ROUNDS
    rng = np.random.default_rng(config.RANDOM_SEED)

    encoder = LabelEncoder().fit(y_train.astype(str))
    base_model = clone(proto_model)
    base_model.fit(X_train, encoder.transform(y_train))
    base_rank = shap_ranking(base_model, X_eval)

    agreements = []
    for r in range(rounds):
        idx = rng.choice(len(X_train), size=len(X_train), replace=True)
        Xb, yb = X_train.iloc[idx], y_train.iloc[idx]
        if yb.nunique() < 2:
            continue
        enc_b = LabelEncoder().fit(yb.astype(str))
        m = clone(proto_model)
        if hasattr(m, "random_state"):
            m.set_params(random_state=config.RANDOM_SEED + r + 1)
        m.fit(Xb, enc_b.transform(yb))
        rank_r = shap_ranking(m, X_eval, seed=config.RANDOM_SEED + r + 1)
        ag = rank_agreement(base_rank, rank_r)
        ag["round"] = r + 1
        agreements.append(ag)
        if verbose:
            print(f"    round {r+1}: top-{ag['k']} overlap {ag['top_k_overlap']:.2f}   "
                  f"spearman {ag['spearman']:.3f}")

    df = pd.DataFrame(agreements)
    summary = {
        "base_ranking": base_rank,
        "rounds": df,
        "mean_top_k_overlap": float(df["top_k_overlap"].mean()) if len(df) else float("nan"),
        "mean_spearman": float(df["spearman"].mean()) if len(df) else float("nan"),
    }
    if verbose and len(df):
        print(f"    mean top-{config.STABILITY_TOP_K} overlap: "
              f"{summary['mean_top_k_overlap']:.3f}")
    return summary
