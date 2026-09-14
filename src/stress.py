"""
Stage 4: red-team stress testing.

The reference model from Stage 2 is re-evaluated under four harder conditions.
Nothing is retrained except where a condition requires it (the leakage-aware and
temporal conditions need a model fitted on their own training side), and in those
cases the same hyperparameters and seed are used so the comparison stays fair.

Conditions
  1. Leakage-aware   deduplicated, no train/test overlap
  2. Temporal shift  train on earlier capture days, test on later ones
  3. Unfamiliar      selected attack classes withheld from training entirely
  4. Adversarial     constrained perturbation of attacker-controllable features
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder

import config
from . import baseline, data as data_mod


# ----------------------------------------------------------------------
# 1. Leakage-aware evaluation
# ----------------------------------------------------------------------
def leakage_aware_split(X, y, test_size=None, seed=None):
    """Deduplicate, then split so no test row appears in training.

    Deduplication happens before the split rather than after, which is the part
    most often got wrong: splitting first and deduplicating each side separately
    leaves cross-boundary duplicates intact.
    """
    from sklearn.model_selection import train_test_split

    seed = seed or config.RANDOM_SEED
    test_size = test_size or config.TEST_SIZE

    h = pd.util.hash_pandas_object(X, index=False)
    keep = ~h.duplicated()
    Xd, yd = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)

    stratify = yd if yd.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        Xd, yd, test_size=test_size, random_state=seed, stratify=stratify)

    return X_tr, X_te, y_tr, y_te, {
        "rows_before_dedup": len(X),
        "rows_after_dedup": len(Xd),
        "duplicates_removed": int(len(X) - len(Xd)),
    }


# ----------------------------------------------------------------------
# 4. Constrained adversarial perturbation
# ----------------------------------------------------------------------
def select_perturbable_features(feature_names) -> list[str]:
    """Pick the features an attacker could plausibly influence.

    Timing and volume are controllable by changing how traffic is sent. Derived
    statistics and protocol flags largely are not. Perturbing everything would
    produce vectors no real traffic could generate, which is the critique
    Merzouk et al. (2022) make of much of the adversarial NIDS literature.
    """
    hints = [h.lower() for h in config.PERTURBABLE_FEATURE_HINTS]
    return [f for f in feature_names if any(h in f.lower() for h in hints)]


def perturb(X: pd.DataFrame, features: list[str], magnitude: float,
            stds: pd.Series, rng, benign_centroid: pd.Series | None = None,
            target_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Perturb attacker-controllable features, optionally toward benign traffic.

    Two modes. With a benign centroid supplied, attack rows are nudged along the
    direction that makes them look more like benign traffic, which is what an
    evading attacker is actually trying to do. Without one, noise is isotropic,
    which measures general brittleness rather than evasion.

    The targeted mode matters for the evasion metric: random noise scatters
    attacks away from the benign region as often as toward it, so evasion rate
    under isotropic noise understates what a deliberate attacker achieves.

    Constraints enforced, following Merzouk et al.'s (2022) validity criteria:
      - only perturbable features are touched            (semantic relations)
      - displacement is scaled to each feature's spread  (value ranges)
      - counts and durations stay non-negative           (value ranges)
      - integer-valued features stay integral            (binary / categorical)
    """
    if magnitude == 0 or not features:
        return X

    Xp = X.copy()
    rows = len(Xp)
    if target_mask is None:
        target_mask = np.ones(rows, dtype=bool)

    for f in features:
        sd = stds.get(f, 0.0)
        if not np.isfinite(sd) or sd == 0:
            continue

        col = Xp[f].to_numpy(dtype="float64")
        step = np.zeros(rows)

        if benign_centroid is not None and f in benign_centroid.index:
            # Step a fixed budget -- magnitude * this feature's standard
            # deviation -- along the direction of the benign centroid.
            #
            # The direction is normalised to a unit sign before scaling. Moving
            # a *fraction of the distance* to the centroid instead would make
            # the step size depend on how far away benign traffic happens to
            # be, which on real flow features spans many orders of magnitude:
            # 1% of the distance in 'Flow Duration' is a vastly larger
            # displacement than 1% in 'SYN Flag Count'. Budgeting in units of
            # each feature's own spread keeps the magnitude axis meaningful and
            # comparable across features, and matches how perturbation budgets
            # are normally reported.
            direction = benign_centroid[f] - col
            unit = np.sign(direction)
            step[target_mask] = (magnitude * sd * unit[target_mask]
                                 + rng.normal(0.0, 0.25 * magnitude * sd,
                                              size=int(target_mask.sum())))
            # Never overshoot past the centroid: an attacker trying to look
            # benign gains nothing by going further than benign.
            over = np.abs(step) > np.abs(direction)
            step[over] = direction[over]
        else:
            step[target_mask] = rng.normal(0.0, magnitude * sd,
                                           size=int(target_mask.sum()))

        col = col + step
        if config.ENFORCE_NON_NEGATIVE:
            col = np.clip(col, 0.0, None)
        if pd.api.types.is_integer_dtype(X[f].dtype):
            col = np.rint(col)
        Xp[f] = col
    return Xp


def evasion_rate(y_true, y_pred, benign=config.BENIGN_LABEL) -> float:
    """Share of genuine attacks that the detector called benign.

    This is the attacker's-eye view of the same event that recall measures from
    the defender's side, and it is the more legible number in a security context.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    attacks = y_true != benign
    if attacks.sum() == 0:
        return float("nan")
    return float((y_pred[attacks] == benign).mean())


def adversarial_sweep(model, encoder, X_test, y_test, feature_names,
                       seed=None, verbose=True):
    """Sweep perturbation magnitude and record degradation as a curve.

    A single robustness figure quoted at one magnitude hides the shape of the
    decline, and the shape is what tells you how much budget an attacker needs.
    """
    rng = np.random.default_rng(seed if seed is not None else config.RANDOM_SEED)
    perturbable = select_perturbable_features(feature_names)
    stds = X_test.std(numeric_only=True)

    # Evasion is a directed goal: the attacker wants the flow to read as benign.
    # Only attack rows are perturbed, and only toward the benign centroid.
    attack_mask = (np.asarray(y_test) != config.BENIGN_LABEL)
    benign_rows = X_test[~attack_mask]
    benign_centroid = benign_rows.mean() if len(benign_rows) else None

    if verbose:
        print(f"  perturbable features: {len(perturbable)} of {len(feature_names)}")
        print(f"  perturbing {int(attack_mask.sum()):,} attack rows toward the benign centroid")

    rows = []
    for mag in config.PERTURBATION_MAGNITUDES:
        Xp = perturb(X_test, perturbable, mag, stds, rng,
                     benign_centroid=benign_centroid, target_mask=attack_mask)
        y_pred = encoder.inverse_transform(model.predict(Xp))
        from sklearn.metrics import f1_score
        rows.append({
            "magnitude": mag,
            "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "evasion_rate": evasion_rate(y_test, y_pred),
        })
        if verbose:
            print(f"    eps={mag:<5} macro-F1 {rows[-1]['macro_f1']:.4f}   "
                  f"evasion {rows[-1]['evasion_rate']:.4f}")

    return pd.DataFrame(rows), perturbable


def adversarial_sweep_averaged(model, encoder, X_test, y_test, feature_names,
                                seeds=None, verbose=True):
    """Run the adversarial sweep under several seeds and average the curve.

    Only the Gaussian jitter in `perturb` differs between seeds -- the
    deterministic step toward the benign centroid does not. That jitter is
    enough to flip a displaced flow into a different attack class rather than
    into benign right at a split threshold, which is what produces the
    non-monotonic dip in evasion rate between eps=0.002 and eps=0.01 on real
    data (see CLAUDE.md, "known real-data behaviour"). Averaging removes the
    single-seed noise from the reported curve; the per-seed runs are returned
    alongside it rather than discarded, so the dip is still inspectable.
    """
    seeds = list(seeds) if seeds is not None else config.ADVERSARIAL_SWEEP_SEEDS
    per_seed = []
    for i, s in enumerate(seeds):
        if verbose:
            print(f"  seed {s} ({i + 1}/{len(seeds)})")
        sweep, perturbable = adversarial_sweep(
            model, encoder, X_test, y_test, feature_names,
            seed=s, verbose=False)
        sweep.insert(0, "seed", s)
        per_seed.append(sweep)

    raw = pd.concat(per_seed, ignore_index=True)
    agg = raw.groupby("magnitude", as_index=False).agg(
        macro_f1=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        weighted_f1=("weighted_f1", "mean"),
        weighted_f1_std=("weighted_f1", "std"),
        evasion_rate=("evasion_rate", "mean"),
        evasion_rate_std=("evasion_rate", "std"),
    ).sort_values("magnitude").reset_index(drop=True)
    agg["n_seeds"] = len(seeds)
    agg[["macro_f1_std", "weighted_f1_std", "evasion_rate_std"]] = (
        agg[["macro_f1_std", "weighted_f1_std", "evasion_rate_std"]].fillna(0.0))

    if verbose:
        print(f"  averaged over {len(seeds)} seeds: {seeds}")
        for _, r in agg.iterrows():
            print(f"    eps={r['magnitude']:<5} macro-F1 {r['macro_f1']:.4f} "
                  f"+/- {r['macro_f1_std']:.4f}   "
                  f"evasion {r['evasion_rate']:.4f} +/- {r['evasion_rate_std']:.4f}")

    return agg, raw, perturbable


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------
def run_all(X, y, day, reference, verbose=True) -> dict:
    """Run every stress condition and collect the results."""
    model, encoder = reference["model"], reference["encoder"]
    proto = baseline.build_models()[reference["best_name"]]
    results = {"Conventional Benchmark": reference["reference"]}
    extra = {}

    # -- leakage-aware -------------------------------------------------
    if verbose:
        print("\n  condition: leakage-aware evaluation")
    X_tr, X_te, y_tr, y_te, dedup = leakage_aware_split(X, y)
    enc2 = LabelEncoder().fit(pd.concat([y_tr, y_te]).astype(str))
    m2 = baseline.fit(clone(proto), X_tr, y_tr, enc2)
    results["Leakage-Aware Evaluation"] = baseline.evaluate(
        m2, X_te, y_te, enc2, "Leakage-Aware Evaluation")
    extra["dedup"] = dedup
    if verbose:
        print(f"    removed {dedup['duplicates_removed']:,} duplicate rows before splitting")
        print(f"    macro-F1 {results['Leakage-Aware Evaluation']['macro_f1']:.4f}")

    # -- temporal shift ------------------------------------------------
    if verbose:
        print("\n  condition: temporal distribution shift")
    try:
        X_tr, X_te, y_tr, y_te = data_mod.temporal_split(X, y, day)
        # Fit on the training classes only. A temporal split routinely leaves
        # whole classes out of the earlier days -- PortScan appears only on
        # Friday in CIC-IDS2017 -- and encoding against the union produces
        # non-contiguous labels that XGBoost rejects. Classes absent from
        # training simply cannot be predicted, which is a real property of
        # this condition rather than something to paper over.
        enc3 = LabelEncoder().fit(y_tr.astype(str))
        m3 = baseline.fit(clone(proto), X_tr, y_tr, enc3)

        # Score only the classes that exist on both sides of the split.
        shared = sorted(set(y_tr) & set(y_te))
        results["Distribution-Shift"] = baseline.evaluate(
            m3, X_te, y_te, enc3, "Distribution-Shift", scoreable_classes=shared)
        extra["temporal_shared_classes"] = shared
        extra["temporal_unseen_classes"] = sorted(set(y_te) - set(y_tr))
        extra["temporal_untested_classes"] = sorted(set(y_tr) - set(y_te))

        if verbose:
            r = results["Distribution-Shift"]
            print(f"    train {len(X_tr):,} rows (early days) -> test {len(X_te):,} rows (later days)")
            print(f"    classes on both sides, and therefore scored: {shared}")
            if extra["temporal_unseen_classes"]:
                print(f"    in test but never trained: {extra['temporal_unseen_classes']}")
            if extra["temporal_untested_classes"]:
                print(f"    trained but absent from test: {extra['temporal_untested_classes']}")
            print(f"    macro-F1 over shared classes: {r['macro_f1']:.4f}")
            print(f"    macro-F1 over all classes:    {r['macro_f1_all_classes']:.4f}")
            if len(shared) < 4:
                print("    NOTE: few shared classes. CIC-IDS2017 ran one attack family")
                print("    per day, so a temporal split is partly a class-disjointness")
                print("    test. Report the shared-class figure and say why.")
    except ValueError as e:
        if verbose:
            print(f"    skipped: {e}")

    # -- unfamiliar attacks --------------------------------------------
    if verbose:
        print("\n  condition: unfamiliar attacks")
    from sklearn.model_selection import train_test_split
    stratify = y if y.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=stratify)
    X_tr2, y_tr2, withheld = data_mod.withhold_classes(X_tr, y_tr)
    if withheld:
        # The encoder is fitted on the *training* classes only. The model
        # cannot predict a class it never saw, which is the entire point of
        # this condition, and it also keeps the encoded labels contiguous
        # (XGBoost rejects gaps). The withheld classes remain in y_te, so
        # recall on them is measured and will be zero unless the model flags
        # them as something other than benign.
        enc4 = LabelEncoder().fit(y_tr2.astype(str))
        m4 = baseline.fit(clone(proto), X_tr2, y_tr2, enc4)
        results["Unfamiliar-Attack"] = baseline.evaluate(
            m4, X_te, y_te, enc4, "Unfamiliar-Attack")
        extra["withheld_classes"] = withheld
        if verbose:
            print(f"    withheld from training: {withheld}")
            print(f"    macro-F1 {results['Unfamiliar-Attack']['macro_f1']:.4f}")
            pc = results["Unfamiliar-Attack"]["per_class"]
            for c in withheld:
                row = pc[pc["class"] == c]
                if len(row):
                    print(f"      recall on unseen {c}: {float(row['recall'].iloc[0]):.4f}")
    elif verbose:
        print("    skipped: none of the configured withhold classes are present")

    # -- adversarial ---------------------------------------------------
    if verbose:
        print("\n  condition: constrained adversarial perturbation")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED, stratify=stratify)
    sweep, sweep_by_seed, perturbable = adversarial_sweep_averaged(
        model, encoder, X_te, y_te, list(X.columns), verbose=verbose)
    extra["adversarial_sweep"] = sweep
    extra["adversarial_sweep_by_seed"] = sweep_by_seed
    extra["perturbable_features"] = perturbable

    worst = sweep.iloc[-1]
    results["Adversarial Robustness"] = {
        "condition": "Adversarial Robustness",
        "macro_f1": float(worst["macro_f1"]),
        "weighted_f1": float(worst["weighted_f1"]),
        "accuracy": float("nan"),
        "evasion_rate": float(worst["evasion_rate"]),
        "per_class": pd.DataFrame(),
        "n_test": len(y_te),
        "at_magnitude": float(worst["magnitude"]),
    }

    return {"results": results, "extra": extra}
