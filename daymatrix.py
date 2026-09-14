#!/usr/bin/env python3
"""
Build the capture-day / attack-class matrix for CIC-IDS2017.

Evidences the claim that the dataset executes one attack family per day, which
is what makes a temporal split degenerate into a class-disjointness test.

Just counts labels per file. No model training, runs in a couple of minutes.

    python daymatrix.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

counts = {}
for f in sorted(RAW.glob("*.csv")):
    try:
        df = pd.read_csv(f, low_memory=False, encoding="cp1252",
                         usecols=lambda c: c.strip().lower() == "label")
    except (UnicodeDecodeError, LookupError):
        df = pd.read_csv(f, low_memory=False, encoding="latin-1",
                         usecols=lambda c: c.strip().lower() == "label")

    col = df.columns[0]
    labels = (df[col].astype(str)
              .str.replace(r"[^\x00-\x7F]+", "-", regex=True)
              .str.replace(r"\s+", " ", regex=True)
              .str.strip())

    stem = f.stem.lower()
    day = next((d for d in DAYS if d.lower() in stem), "Unknown")
    for lab, n in labels.value_counts().items():
        counts[(day, lab)] = counts.get((day, lab), 0) + int(n)
    print(f"  {f.name:<58} {len(df):>9,} rows  [{day}]")

classes = sorted({c for _, c in counts}, key=lambda c: -sum(
    v for (d, cc), v in counts.items() if cc == c))
mat = np.array([[counts.get((d, c), 0) for d in DAYS] for c in classes], float)

# Share of each class that falls on each day. The point is concentration, not
# volume: a class whose entire population sits on one day cannot appear on both
# sides of a temporal split.
share = mat / np.clip(mat.sum(axis=1, keepdims=True), 1, None)

fig, ax = plt.subplots(figsize=(7.0, 5.4), dpi=220)
im = ax.imshow(share, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")

ax.set_xticks(range(len(DAYS)))
ax.set_xticklabels(DAYS, fontsize=9)
ax.set_yticks(range(len(classes)))
ax.set_yticklabels([f"{c}  ({int(mat[i].sum()):,})" for i, c in enumerate(classes)],
                   fontsize=8.2)

for i in range(len(classes)):
    for j in range(len(DAYS)):
        if mat[i, j] == 0:
            continue
        ax.text(j, i, f"{100 * share[i, j]:.0f}%", ha="center", va="center",
                fontsize=7.6,
                color="white" if share[i, j] > 0.6 else "#1A1A1A",
                fontweight="bold" if share[i, j] > 0.95 else "normal")

ax.axvline(2.5, color="#14427A", linewidth=2.4)

# The split marker is set vertically along the line itself. Placing it in the
# margin alongside the train/test brackets made the three labels collide.
ax.text(2.5, len(classes) / 2.0 - 0.5, " temporal split ", fontsize=7.8,
        color="#14427A", fontweight="bold", rotation=90,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                  edgecolor="#14427A", linewidth=0.8, alpha=0.95))

ax.text(1.0, -0.72, "train  (Mon - Wed)", fontsize=8.2, color="#14427A",
        ha="center", va="center", fontweight="bold")
ax.text(3.5, -0.72, "test  (Thu - Fri)", fontsize=8.2, color="#14427A",
        ha="center", va="center", fontweight="bold")

ax.set_title("Attack class distribution across CIC-IDS2017 capture days\n"
             "percentage of each class occurring on each day; total support in "
             "parentheses", fontsize=10.5, pad=26)
fig.colorbar(im, ax=ax, label="share of class on that day", shrink=0.8)

fig.savefig(OUT / "figure7_capture_days.png", dpi=220, bbox_inches="tight",
            facecolor="white")
print(f"\nwrote {OUT / 'figure7_capture_days.png'}")

tab = pd.DataFrame(mat.astype(int), index=classes, columns=DAYS)
tab.to_csv("outputs/tables/capture_day_matrix.csv")
print("wrote outputs/tables/capture_day_matrix.csv\n")

single = [c for i, c in enumerate(classes) if share[i].max() > 0.99]
print(f"Classes occurring almost entirely on a single day: "
      f"{len(single)} of {len(classes)}")
for c in single:
    i = classes.index(c)
    print(f"  {c:<30} {DAYS[int(share[i].argmax())]}")
