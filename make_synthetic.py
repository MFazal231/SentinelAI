#!/usr/bin/env python3
"""
Generate a synthetic dataset shaped like CIC-IDS2017.

This exists so the pipeline can be developed and verified before the real
dataset is downloaded. It reproduces the *structure* that makes CIC-IDS2017
awkward to work with:

  - the same class names and the same brutal imbalance (benign ~80%,
    Heartbleed a handful of rows)
  - flow-style feature names split across five capture days
  - identifier columns that must be dropped, with attack traffic deliberately
    concentrated on a few source IPs so the leakage screen has something real
    to find
  - infinities in the rate features wherever duration is zero
  - duplicated rows, including some that cross the train/test boundary
  - a distribution that drifts across the week, so the temporal-shift test
    measures something rather than nothing

The numbers it produces are meaningless. The point is that every stage of the
pipeline gets exercised against realistic structure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

OUT = config.ROOT / "data" / "synthetic"
OUT.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(config.RANDOM_SEED)

# Class -> (share of rows, difficulty). Mirrors the real dataset's shape:
# heavily benign, a long tail of tiny attack classes.
CLASSES = {
    "BENIGN":          (0.800, 0.0),
    "DoS Hulk":        (0.080, 0.8),
    "PortScan":        (0.055, 0.9),
    "DDoS":            (0.035, 0.85),
    "DoS GoldenEye":   (0.012, 0.6),
    "FTP-Patator":     (0.008, 0.7),
    "SSH-Patator":     (0.006, 0.6),
    "Bot":             (0.0025, 0.25),
    "Web Attack XSS":  (0.0010, 0.15),
    "Infiltration":    (0.0004, 0.12),
    "Heartbleed":      (0.0001, 0.30),
}

FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
    "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Bwd IAT Total", "Bwd IAT Mean", "Fwd PSH Flags", "Fwd Header Length",
    "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance", "FIN Flag Count",
    "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward",
    "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

# Attack traffic concentrated on a few sources, exactly as in the real capture.
# This is what makes the identifier columns leak.
ATTACKER_IPS = ["205.174.165.73", "205.174.165.69", "192.168.10.50"]
BENIGN_IPS = [f"192.168.10.{i}" for i in range(1, 40)]


def make_rows(label: str, n: int, day_index: int, difficulty: float) -> pd.DataFrame:
    """Generate n flows for one class on one day.

    Each class gets its own feature-space centre, offset by `difficulty` so
    harder classes sit closer to benign. A small drift term shifts every centre
    across the week, which is what the temporal-shift test picks up.
    """
    n_feat = len(FEATURES)
    seed = abs(hash(label)) % (2 ** 31)
    cls_rng = np.random.default_rng(seed)

    centre = cls_rng.normal(0, 1.0, n_feat)
    if label == "BENIGN":
        centre *= 0.25
    else:
        # difficulty 0 -> far from benign, 1 -> heavily overlapping with it
        centre *= (1.0 - 0.85 * difficulty)

    # Drift is deliberately substantial so the temporal-shift condition has
    # something to detect rather than reporting a flat profile.
    drift = 0.55 * day_index * cls_rng.normal(0, 1, n_feat)
    spread = 0.9 + 1.1 * difficulty

    vals = RNG.normal(centre + drift, spread, size=(n, n_feat))
    vals = np.expm1(np.clip(vals, -4, 6)) * 55
    vals = np.clip(vals, 0, None)

    df = pd.DataFrame(vals, columns=FEATURES)

    # Counts and flags are integers in the real data, but rate features ending
    # in "/s" stay floating point -- they are the ones that go infinite below.
    for c in FEATURES:
        if c.endswith("/s"):
            continue
        if any(k in c for k in ("Packets", "Flag", "Count", "Header", "Win_bytes",
                                "act_data", "min_seg")):
            df[c] = np.rint(df[c]).astype("int64")

    # Rate features blow up to infinity when duration is zero. The real CSVs
    # are full of this and it is the first thing that breaks a naive loader.
    zero_dur = RNG.random(n) < 0.012
    df.loc[zero_dur, "Flow Duration"] = 0
    df.loc[zero_dur, "Flow Bytes/s"] = np.inf
    df.loc[zero_dur, "Flow Packets/s"] = np.inf

    # A few genuinely empty rows, as documented by Rosay et al.
    empty = RNG.random(n) < 0.004
    df.loc[empty, :] = 0

    is_attack = label != "BENIGN"
    df.insert(0, "Flow ID", [f"flow-{RNG.integers(1e9)}" for _ in range(n)])
    df.insert(1, "Source IP", RNG.choice(ATTACKER_IPS if is_attack else BENIGN_IPS, n))
    df.insert(2, "Source Port", RNG.integers(1024, 65535, n))
    df.insert(3, "Destination IP", RNG.choice(BENIGN_IPS, n))
    df.insert(4, "Destination Port", RNG.choice([80, 443, 22, 21, 8080], n))
    df.insert(5, "Timestamp", pd.Timestamp("2017-07-03") + pd.Timedelta(days=day_index))

    df[config.LABEL_COL] = label
    return df


def main(total_rows: int = 60_000):
    print(f"Generating ~{total_rows:,} synthetic flows shaped like CIC-IDS2017\n")

    for day_index, day in enumerate(DAYS):
        frames = []
        for label, (share, difficulty) in CLASSES.items():
            # Attacks were not evenly spread across the capture week.
            if label != "BENIGN":
                weight = [0.05, 0.30, 0.20, 0.25, 0.20][day_index]
            else:
                weight = 0.2
            n = max(int(total_rows * share * weight * len(DAYS) / len(DAYS)), 0)
            n = max(n, 3) if share < 0.001 else n
            if n == 0:
                continue
            frames.append(make_rows(label, n, day_index, difficulty))

        day_df = pd.concat(frames, ignore_index=True)

        # Duplicate rows, as in every intrusion dataset ever released.
        n_dup = int(0.05 * len(day_df))
        if n_dup:
            dup = day_df.sample(n=n_dup, random_state=config.RANDOM_SEED + day_index)
            day_df = pd.concat([day_df, dup], ignore_index=True)

        day_df = day_df.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)

        path = OUT / f"{day}-WorkingHours.pcap_ISCX.csv"
        day_df.to_csv(path, index=False)
        counts = day_df[config.LABEL_COL].value_counts()
        print(f"  {path.name:<45} {len(day_df):>8,} rows  "
              f"({counts.get('BENIGN', 0):,} benign, {len(counts)} classes)")

    print(f"\nWritten to {OUT.relative_to(config.ROOT)}/")
    print("Run:  python run_pipeline.py --data-dir data/synthetic\n")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60_000)
