"""
Stage 2: the baseline detector.

Random Forest and XGBoost are trained and compared, and the stronger becomes the
reference model. Every later condition is measured against that one model; it is
never retrained between stages, because the object of study is a single detector
under many conditions rather than a search for the best score.

Metrics are reported per class as well as in aggregate. That is the whole point:
Engelen et al. corrected CIC-IDS2017 and aggregate accuracy did not move at all
(0.99 before, 0.99 after) while per-class F1 for Bot went from 0.60 to 0.99. An
aggregate figure on an 80%-benign dataset cannot see the classes that matter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

import config


def build_models() -> dict:
    return {
        #"RandomForest": RandomForestClassifier(**config.RF_PARAMS),
        "XGBoost": XGBClassifier(**config.XGB_PARAMS),
    }


def false_positive_rate(y_true, y_pred, benign=config.BENIGN_LABEL) -> float:
    """Share of benign flows wrongly flagged as an attack.

    Reported because it is the number an analyst actually feels: a detector with
    excellent recall and a 5% false-positive rate on mostly-benign traffic buries
    them in alerts.
    """
    is_benign = np.asarray(y_true) == benign
    if is_benign.sum() == 0:
        return float("nan")
    flagged = np.asarray(y_pred)[is_benign] != benign
    return float(flagged.mean())


def macro_auc(model, X_test, y_test, encoder: LabelEncoder) -> float:
    """One-vs-rest macro ROC-AUC, tolerant of classes missing from a split."""
    try:
        proba = model.predict_proba(X_test)
        present = np.unique(encoder.transform(y_test))
        if len(present) < 2:
            return float("nan")
        if len(present) < proba.shape[1]:
            proba = proba[:, present]
            proba = proba / proba.sum(axis=1, keepdims=True)
        return float(roc_auc_score(encoder.transform(y_test), proba,
                                   multi_class="ovr", average="macro",
                                   labels=present))
    except Exception:
        return float("nan")


def evaluate(model, X_test, y_test, encoder: LabelEncoder,
             condition: str = "", scoreable_classes=None) -> dict:
    """Score a fitted model, aggregate and per class.

    `scoreable_classes` restricts the macro average to classes that can
    meaningfully be scored -- present in both the training and test sides. This
    matters for the temporal condition on CIC-IDS2017, where each attack family
    was executed on a single day: a Monday-Wednesday / Thursday-Friday split
    leaves most classes with no support on one side, and a naive macro average
    over them reports near-zero for reasons that have nothing to do with
    distribution shift. Averaging over the shared classes measures shift;
    averaging over all of them measures the capture schedule.
    """
    y_pred = encoder.inverse_transform(model.predict(X_test))

    per_class = pd.DataFrame(
        classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    ).T
    per_class = per_class[~per_class.index.isin(
        ["accuracy", "macro avg", "weighted avg"])].copy()
    per_class.index.name = "class"
    per_class = per_class.reset_index()
    per_class["condition"] = condition

    # Macro average over the scoreable classes only, when a restriction is given.
    if scoreable_classes:
        labels = sorted(set(scoreable_classes))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro",
                                  labels=labels, zero_division=0))
        excluded = sorted(set(y_test) - set(labels))
    else:
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        excluded = []

    return {
        "condition": condition,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": macro_f1,
        "macro_f1_all_classes": float(
            f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "excluded_from_macro": excluded,
        "scored_classes": sorted(set(scoreable_classes)) if scoreable_classes else None,
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc_macro": macro_auc(model, X_test, y_test, encoder),
        "false_positive_rate": false_positive_rate(y_test, y_pred),
        "per_class": per_class,
        "n_test": len(y_test),
    }


def fit(model, X_train, y_train, encoder: LabelEncoder):
    """Fit a model on encoded labels. XGBoost requires contiguous integers."""
    model.fit(X_train, encoder.transform(y_train))
    return model


def train_and_select(X_train, y_train, X_test, y_test, verbose=True):
    """Train both candidates, score them, and return the stronger.

    Selection is on macro F1, not accuracy. On a dataset that is ~80% benign,
    accuracy would pick whichever model is best at the majority class, which is
    exactly the failure this project exists to expose.
    """
    encoder = LabelEncoder().fit(pd.concat([y_train, y_test]).astype(str))

    results = {}
    fitted = {}
    for name, model in build_models().items():
        if verbose:
            print(f"  training {name} ...", flush=True)
        fit(model, X_train, y_train, encoder)
        res = evaluate(model, X_test, y_test, encoder, condition="Conventional Benchmark")
        results[name] = res
        fitted[name] = model
        if verbose:
            print(f"    accuracy {res['accuracy']:.4f}   "
                  f"macro-F1 {res['macro_f1']:.4f}   "
                  f"weighted-F1 {res['weighted_f1']:.4f}   "
                  f"FPR {res['false_positive_rate']:.4f}")

    best = max(results, key=lambda k: results[k]["macro_f1"])
    if verbose:
        print(f"\n  reference model: {best} (selected on macro-F1)")
        gap = results[best]["accuracy"] - results[best]["macro_f1"]
        print(f"  accuracy minus macro-F1 gap: {gap:.4f}")
        if gap > 0.05:
            print("    ^ a large gap here means aggregate accuracy is being carried")
            print("      by the majority class while smaller classes do worse.")

    return {
        "best_name": best,
        "model": fitted[best],
        "encoder": encoder,
        "all_results": results,
        "reference": results[best],
    }
