# SentinelAI

**A red-team benchmarking framework for trustworthy network intrusion detection.**

Most ML-based intrusion detectors are judged on a single accuracy figure from a
single test split. SentinelAI takes one trained detector and measures how much of
that figure survives contact with harder conditions: a leakage-aware re-split,
traffic that has drifted over time, attack categories withheld from training, and
an adversary nudging traffic features to slip past it.

Every result is reported **per class and per condition**, never as one headline
number — because a single aggregate figure is exactly what hides this kind of
failure.

---

## Quick start

```bash
git clone <your-repo-url> && cd sentinelai
pip install -r requirements.txt
```

**Try it immediately, without downloading anything:**

```bash
python make_synthetic.py
python run_pipeline.py --data-dir data/synthetic
```

This generates a dataset shaped like CIC-IDS2017 — same class names, same
imbalance, same infinities in the rate columns, same duplicated rows — and runs
all six stages against it. The numbers are meaningless; the point is that every
stage works before you spend time on the real download. Takes about five minutes.

**Run it for real:**

```bash
# 1. Download CIC-IDS2017 (MachineLearningCSV distribution, ~220 MB zipped)
#    https://www.unb.ca/cic/datasets/ids-2017.html
# 2. Unzip the eight CSVs into data/raw/
# 3. Run
python run_pipeline.py
```

Keep the original filenames. The pipeline reads the capture day out of them
(`Monday-WorkingHours...`), and the temporal-shift test needs it.

### Options

```bash
python run_pipeline.py --sample 300000   # subsample rows while iterating
python run_pipeline.py --skip-shap       # skip the slowest stage
python run_pipeline.py --data-dir PATH   # read CSVs from elsewhere
streamlit run dashboard.py               # explore the results
```

---

## What it does

| Stage | Module | Output |
|---|---|---|
| 1 Load and prepare | `src/data.py` | Cleaned features, identifier columns removed |
| 2 Baseline detector | `src/baseline.py` | RF vs XGBoost, reference model selected on macro-F1 |
| 3 Dataset audit | `src/audit.py` | Duplicates, train/test overlap, class support, leakage screen |
| 4 Stress tests | `src/stress.py` | Four harder evaluation conditions |
| 5 Trust checks | `src/trust.py` | ECE, MCE, SHAP attribution and stability |
| 6 Report | `src/figures.py` | Four figures, reliability profile, per-class table |

### The four stress conditions

**Leakage-aware.** Deduplicate *before* splitting, so no test row appears in
training. Splitting first and deduplicating each side separately leaves
cross-boundary duplicates intact — this is the part most often got wrong.

**Temporal shift.** Train on Monday–Wednesday, test on Thursday–Friday. Reflects
the order traffic actually arrived instead of shuffling across the week.

**Unfamiliar attacks.** Selected attack classes are withheld from training
entirely and still scored at test time, measuring whether the detector flags an
attack family it has never been shown.

**Constrained adversarial perturbation.** Only features an attacker could
plausibly influence are perturbed — timing, volume, packet sizes — scaled to each
feature's own spread, clipped non-negative, integers kept integral. Attack rows
move toward the benign centroid, because evasion is a directed goal rather than
random noise. Magnitude is swept so degradation reads as a curve.

---

## Outputs

```
outputs/figures/
  figure2_adversarial.png     detection F1 and evasion rate vs perturbation
  figure3_calibration.png     reliability diagram, conventional vs shifted
  figure4_shap.png            mean |SHAP| per feature
  figure5_profile.png         consolidated reliability profile

outputs/tables/
  reliability_profile.csv     one row per condition
  per_class_f1.csv            per-class F1 across every condition
  class_support.csv           row counts, and which classes are too small to trust
  leakage_screen.csv          features that separate classes suspiciously well
  adversarial_sweep.csv       the full perturbation curve
  shap_ranking.csv            feature attribution ranking
  run_manifest.json           every parameter and headline result from the run
```

`per_class_f1.csv` is the one to look at first. It is where a failure that
aggregate accuracy cannot see becomes visible.

---

## Requirements

Python 3.9+. No GPU needed — tree ensembles run efficiently on CPU, which is
part of why the framework uses them. About 8 GB RAM for the full dataset; use
`--sample` if that is tight.

---

## Status

The framework is implemented and verified end to end on synthetic data.

**It has not yet been run on the real CIC-IDS2017 dataset.** Until it has, the
figures in the accompanying paper remain illustrative placeholders and are
labelled as such. Running this pipeline produces their measured replacements.

UNSW-NB15 support is not implemented yet; `src/data.py` currently assumes the
CIC-IDS2017 column layout.

---

## Background

The design follows directly from a specific published result. Engelen et al.
(IEEE SPW 2021) corrected serious defects in CIC-IDS2017 and found that aggregate
accuracy did not move at all — 0.99 before, 0.99 after — while per-class F1 for
the Bot class went from 0.60 to 0.99 and Web Attack XSS from 0.18 to 0.79.

The aggregate number was not merely optimistic. It was blind. Everything in this
repository that looks like an unusual reporting choice traces back to that.

Key references: Engelen et al. (SPW 2021) · Rosay et al. (ICISSP 2022) ·
Tavallaee et al. (CISDA 2009) · Arp et al. (USENIX Security 2022) ·
Merzouk et al. (Ann. Telecommun. 2022) · Guo et al. (ICML 2017) ·
Lundberg & Lee (NIPS 2017)
