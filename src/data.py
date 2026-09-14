"""
Stage 1: loading, cleaning and preprocessing.

Handles the practical messiness of the released CIC-IDS2017 CSVs: inconsistent
column naming, infinite values in rate features, and the identifier columns that
have to be removed before any model sees the data.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

import config


# ----------------------------------------------------------------------
# Column-name handling
# ----------------------------------------------------------------------
def _norm(name: str) -> str:
    """Normalise a column name for matching: lowercase, collapse whitespace."""
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip stray whitespace from column names.

    The released CSVs have leading spaces on many columns (' Flow Duration'),
    which silently breaks any lookup by literal name.
    """
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in df.columns]
    return df


def find_label_column(df: pd.DataFrame) -> str:
    """Locate the label column regardless of casing or spacing."""
    for col in df.columns:
        if _norm(col) == _norm(config.LABEL_COL):
            return col
    raise KeyError(
        f"No label column found. Looked for {config.LABEL_COL!r}. "
        f"Columns present: {list(df.columns)[:12]}..."
    )


def drop_identifier_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Remove flow-identifier columns.

    Returns the reduced frame and the list of columns actually dropped, so the
    audit can report it rather than the caller taking it on trust.
    """
    wanted = {_norm(c) for c in config.IDENTIFIER_COLUMNS}
    dropped = [c for c in df.columns if _norm(c) in wanted]
    return df.drop(columns=dropped), dropped


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def load_raw(path=None, verbose: bool = True) -> pd.DataFrame:
    """Load every CSV in the raw data directory and concatenate.

    A 'Day' column is derived from each filename, since the temporal-shift test
    needs to know which capture day a flow came from and the MachineLearningCSV
    distribution drops the timestamp.
    """
    path = path or config.DATA_RAW
    csvs = sorted(path.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"No CSV files in {path}. Download the CIC-IDS2017 "
            f"MachineLearningCSV distribution and unzip it there. See README."
        )

    days = ("monday", "tuesday", "wednesday", "thursday", "friday")
    frames = []
    for f in csvs:
        # The released CSVs are cp1252, not UTF-8. The web-attack labels contain
        # a 0x96 en dash that decodes to a replacement character under UTF-8,
        # producing class names like "Web Attack ? Brute Force" that then appear
        # in every table and figure. latin-1 never fails to decode, so it is the
        # safe fallback if cp1252 also chokes on a given file.
        try:
            part = pd.read_csv(f, low_memory=False, encoding="cp1252")
        except (UnicodeDecodeError, LookupError):
            part = pd.read_csv(f, low_memory=False, encoding="latin-1")
        part = clean_column_names(part)
        stem = f.stem.lower()
        day = next((d.capitalize() for d in days if d in stem), "Unknown")
        part["Day"] = day
        frames.append(part)
        if verbose:
            print(f"  loaded {f.name:<55} {len(part):>9,} rows  [{day}]")

    df = pd.concat(frames, ignore_index=True)
    if verbose:
        print(f"  total {len(df):,} rows, {df.shape[1]} columns")
    return df


# ----------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------
def clean(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean the frame and return it with a record of what was removed.

    Rate features such as 'Flow Bytes/s' contain infinities wherever duration
    was zero. Those become NaN and are dropped along with genuinely missing
    values.
    """
    stats = {"rows_in": len(df)}
    df = df.copy()

    label_col = find_label_column(df)
    df[label_col] = df[label_col].astype(str).str.strip()

    # Normalise the web-attack label separator to a plain hyphen.
    #
    # The shipped CSVs contain a mangled separator in labels like
    # "Web Attack - Brute Force". Depending on how the file was written and how
    # it is read back it surfaces as an en dash, as U+FFFD, or as the mojibake
    # sequence "ï¿½" (the UTF-8 bytes of U+FFFD decoded as cp1252). Matching any
    # one spelling is fragile, so replace every run of non-ASCII characters
    # instead -- no legitimate CIC-IDS2017 class name contains one.
    df[label_col] = (df[label_col]
                     .str.replace(r"[^\x00-\x7F]+", "-", regex=True)
                     .str.replace(r"\s+", " ", regex=True)
                     .str.strip())

    numeric = df.select_dtypes(include=[np.number]).columns
    n_inf = int(np.isinf(df[numeric].to_numpy(dtype="float64", na_value=np.nan)).sum())
    df[numeric] = df[numeric].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna()
    stats["infinite_values"] = n_inf
    stats["rows_dropped_na"] = before - len(df)

    # Constant columns carry no information and break scaling.
    const = [c for c in df.select_dtypes(include=[np.number]).columns if df[c].nunique() <= 1]
    df = df.drop(columns=const)
    stats["constant_columns_dropped"] = const

    stats["rows_out"] = len(df)
    if verbose:
        print(f"  infinities replaced: {n_inf:,}")
        print(f"  rows dropped (NaN):  {stats['rows_dropped_na']:,}")
        print(f"  constant cols dropped: {len(const)}")
        print(f"  rows remaining:      {len(df):,}")
    return df, stats


def prepare(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Split into features, labels and day, dropping identifiers.

    Returns (X, y, day, meta). X contains numeric features only.
    """
    label_col = find_label_column(df)
    y = df[label_col].astype(str).str.strip()
    day = df["Day"] if "Day" in df.columns else pd.Series("Unknown", index=df.index)

    X = df.drop(columns=[label_col])
    if "Day" in X.columns:
        X = X.drop(columns=["Day"])

    X, dropped = drop_identifier_columns(X)
    X = X.select_dtypes(include=[np.number])

    meta = {
        "identifier_columns_dropped": dropped,
        "n_features": X.shape[1],
        "feature_names": list(X.columns),
    }
    if verbose:
        print(f"  identifier columns dropped: {dropped if dropped else 'none present'}")
        print(f"  features retained: {X.shape[1]}")
    return X.reset_index(drop=True), y.reset_index(drop=True), day.reset_index(drop=True), meta


# ----------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------
def temporal_split(X, y, day):
    """Train on earlier capture days, test on later ones.

    This is the distribution-shift condition: it reflects the order traffic
    actually arrived instead of shuffling across the whole week.
    """
    train_mask = day.isin(config.TEMPORAL_TRAIN_DAYS)
    test_mask = day.isin(config.TEMPORAL_TEST_DAYS)
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise ValueError(
            "Temporal split produced an empty side. Check that filenames contain "
            "day names so the 'Day' column is populated."
        )
    return (X[train_mask], X[test_mask], y[train_mask], y[test_mask])


def withhold_classes(X_train, y_train, classes=None):
    """Remove selected attack classes from the training set entirely.

    The model is still scored on them at test time, so this measures whether it
    can flag an attack family it has never been shown.
    """
    classes = classes or config.WITHHELD_ATTACK_CLASSES
    present = [c for c in classes if c in set(y_train)]
    keep = ~y_train.isin(present)
    return X_train[keep], y_train[keep], present
