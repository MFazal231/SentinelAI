# SentinelAI

Red-team benchmarking framework for ML-based network intrusion detection.
B.Tech major project, Dept. of CSE, ABES Engineering College, session 2026-27.

Nishant Patel, Mohammad Fazal, Nishant Luthra. Guide: Mr. Gaurav Vats.

---

## What this project is

A **measurement protocol**, not a detector. It takes one trained intrusion
detector and pushes it through a fixed battery of harder conditions, then reports
how much of its benchmark score survives.

It deliberately does **not** propose a new detection algorithm, and it does not
improve robustness — it measures it. Keep that boundary when adding features:
anything that makes the detector better rather than better-understood belongs in
a different project.

## The one finding that drives every design decision

Engelen et al. (IEEE SPW 2021) corrected serious defects in CIC-IDS2017.
**Aggregate accuracy did not move: 0.99 before, 0.99 after.** Per-class F1 moved
enormously — Bot 0.60 → 0.99, Web Attack XSS 0.18 → 0.79.

The reason is class imbalance. Benign traffic is ~80% of CIC-IDS2017 (2.27M of
2.83M flows); the Bot class is 1,956 flows, 0.07%. Going from catastrophic to
perfect on Bot moves overall accuracy by hundredths of a percent.

**Consequence for this codebase: never report a single aggregate figure as the
headline.** Macro-F1 is the comparison metric throughout, and per-class tables
are a first-class output rather than a diagnostic. Model selection in
`baseline.train_and_select` is on macro-F1 for this reason. If you are tempted
to switch it to accuracy, you have reintroduced the exact failure the project
exists to expose.

## Layout

```
config.py              every parameter that affects a result
make_synthetic.py      generates CIC-IDS2017-shaped fake data for testing
run_pipeline.py        orchestrates all six stages
dashboard.py           Streamlit dashboard over outputs/
src/
  data.py              Stage 1  load, clean, drop identifiers, splits
  baseline.py          Stage 2  RF vs XGBoost, metrics
  audit.py             Stage 3  duplicates, leakage, class support
  stress.py            Stage 4  leakage-aware / temporal / unfamiliar / adversarial
  trust.py             Stage 5  ECE, MCE, SHAP attribution and stability
  figures.py           Stage 6  the four paper figures and the profile
outputs/figures/       figure2..figure5 png
outputs/tables/        csv results + run_manifest.json
```

## Running it

```bash
pip install -r requirements.txt

# Without the real dataset (verifies the pipeline works):
python make_synthetic.py
python run_pipeline.py --data-dir data/synthetic

# With the real dataset (see README for the download):
python run_pipeline.py
python run_pipeline.py --sample 300000   # subsample while iterating
python run_pipeline.py --skip-shap       # skip the slowest stage

streamlit run dashboard.py
```

Full synthetic run takes about 5 minutes. SHAP stability is most of it.

## Invariants — do not break these

**Identifier columns are dropped before training.** Flow ID, source/destination
IP, source/destination port, timestamp. Keeping them lets the model memorise
which hosts attacked during the capture window instead of learning what attacks
look like. `config.IDENTIFIER_COLUMNS` is the list; `data.drop_identifier_columns`
reports what it actually removed so the audit can print it rather than assume it.

**The reference model is not retrained between conditions** unless a condition
structurally requires its own fit (leakage-aware and temporal both do, because
they define their own training side). Where a refit happens, use `clone()` on the
prototype so hyperparameters and seed match.

**Adversarial perturbation is constrained.** Only features an attacker could
plausibly influence (`config.PERTURBABLE_FEATURE_HINTS` — timing, volume, packet
sizes), scaled to each feature's own spread, clipped non-negative, integers kept
integral. Perturbation is also *targeted*: attack rows move toward the benign
centroid, because evasion is a directed goal. Isotropic noise measures
brittleness, not evasion, and understates what a real attacker achieves.

Basis: Merzouk et al. (2022) — perturbing feature vectors without regard for the
structure of network data produces examples no attacker could transmit. Their
four validity criteria are value ranges, binary values, multiple category
membership, semantic relations between features.

**ECE bin count is reported with every ECE value.** ECE is bin-count sensitive.
`config.ECE_BINS = 15`, following Guo et al. (ICML 2017). MCE is reported
alongside because the worst confidence band matters more than the average for a
security detector.

**Seeds everywhere.** `config.RANDOM_SEED` is threaded through every split,
model and sampler. A framework arguing for trustworthy measurement cannot have
irreproducible runs.

## Current status: EXECUTED on real data

The pipeline has been run in full on CIC-IDS2017 (2,827,876 flows after
cleaning, 69 features, 15 classes). Runtime was 58 minutes on a consumer laptop
with RandomForest disabled and SHAP skipped; roughly 1h45m with everything on.

The paper now reports measured results. The illustrative-placeholder framing is
gone from it entirely. Do not reintroduce that language.

### Headline measured results

| Condition | macro-F1 |
|---|---|
| Conventional benchmark | 0.8867 |
| Leakage-aware evaluation | 0.8796 |
| Unfamiliar attacks (Bot, PortScan withheld) | 0.7600 |
| Adversarial, eps = 0.4 | 0.1045 |

Accuracy under conventional evaluation is 0.9987, against macro-F1 0.8867. That
0.112 gap is the project's whole argument, measured.

Audit: 594,982 exact duplicate flows (21.04%), 628,405 near-duplicates (22.22%),
82,458 flows in 270 groups sharing a feature vector while carrying disagreeing
labels, 164,410 test flows (23.26%) also present in training under a
conventional split.

Calibration: ECE 0.0002 / MCE 0.3951 conventionally; ECE 0.2309 / MCE 0.8886
under the temporal split. Always report MCE alongside ECE here -- the ECE alone
looks like perfect calibration and is not.

Explanation stability: mean top-10 overlap 0.850, mean Spearman 0.929.

Class support reproduces the published distribution exactly (BENIGN 2,271,320;
Bot 1,956; XSS 652; Heartbleed 11; SQL Injection 21; Infiltration 36), which is
a useful external check that the loader is correct.

### Two findings worth protecting

**1. The SHAP result.** The reference model's strongest attributions are
Init_Win_bytes_forward, Flow IAT Min, Init_Win_bytes_backward and
min_seg_size_forward, with Fwd Header Length ninth. Engelen et al. named
Init Win bytes Fwd, Min Seg Size Fwd, Fwd Header Len and Total Fwd Pkt as the
features a classifier relies on when it learns the dataset's flow-construction
artefacts rather than attack behaviour. Three of four appear in the top nine
here, two in the top four. This is an independent recovery of a published
shortcut-learning signature by a different method, and it is the strongest
result in the paper.

**2. The capture-day limitation.** CIC-IDS2017 executes one attack family per
day: Monday benign only, Tuesday the Patators, Wednesday DoS variants and
Heartbleed, Thursday web attacks and Infiltration, Friday Bot/PortScan/DDoS.
A Monday-Wednesday / Thursday-Friday split therefore leaves BENIGN as the only
class present on both sides, so the temporal condition cannot measure
distribution shift for attack traffic at all.

The condition is reported as "Benign Traffic Drift" (BENIGN F1 0.999 -> 0.865)
and shown separately in the profile figure, because it is not commensurable
with the macro-F1 bars. Do not put it back in the same series. The wider point
is a finding about the benchmark rather than about any detector.

## Known limitations, stated honestly

- Evaluation is retrospective on benchmark captures. Nothing here says anything
  about throughput or live load.
- A defect common to both CIC-IDS2017 and UNSW-NB15 would pass unnoticed.
- The audit only screens for defect classes already documented in the literature.
- Adversarial results use a constrained feature-space threat model, weaker than
  an end-to-end attack that must emit valid packets. Read the numbers as a lower
  bound on attacker effort, not a guarantee.
- UNSW-NB15 support is not implemented yet. `data.load_raw` assumes the
  CIC-IDS2017 MachineLearningCSV column layout.

## Relationship to the paper

The IEEE paper reports the measured results of this pipeline. Figures are
produced by the run and dropped straight in:

| Paper figure | Produced by |
|---|---|
| Figure 2, adversarial | `outputs/figures/figure2_adversarial.png` |
| Figure 3, calibration | `outputs/figures/figure3_calibration.png` |
| Figure 4, SHAP | `outputs/figures/figure4_shap.png` |
| Figure 5, profile | `outputs/figures/figure5_profile.png` |

When those are swapped in, Section VI's italic disclaimer paragraph comes out,
along with the "illustrative" wording in the captions, the abstract's final
sentence, and the first paragraph of Limitations.

**The paper is written. Section VI reports measured results across eight
subsections. If you change a number in the code, the paper is now wrong
until it is updated too -- they are coupled.**

## Datasets

**CIC-IDS2017** (primary) — Sharafaldin et al., ICISSP 2018. Captured Mon 3 to
Fri 7 July 2017. ~2,830,743 flows. MachineLearningCSV distribution: 78 features
plus a label column. Authors describe 7 attack families; the CSVs expose 15
labels. Severe tail: Heartbleed 11 flows, SQL Injection 21, Infiltration 36.

**UNSW-NB15** (secondary, not yet wired up) — Moustafa & Slay, MilCIS 2015.
~2,540,044 records, 47 features plus 2 label columns, 9 attack families.
Standard partition 175,341 train / 82,332 test. Note the paper says "49
features", which counts the two label columns.

## Style

Comments explain *why*, not *what*. Most non-obvious choices here are traceable
to a published finding — cite it in the comment, the way the existing modules do.
Prefer a docstring that states the reasoning over a clever one-liner.


## Bugs already fixed -- do not reintroduce

Three defects surfaced only on real data. The synthetic generator cannot catch
them, so they are recorded here.

**Non-contiguous label encoding.** Any condition that trains on a subset of
classes (unfamiliar attacks, temporal split) must fit its LabelEncoder on the
*training* classes only. Encoding against the union of train and test produces
gaps in the integer range and XGBoost rejects it outright.

**Perturbation budget.** An earlier version moved a fraction of the distance to
the benign centroid while labelling the axis "fraction of standard deviation".
On features spanning eight orders of magnitude those are not the same thing, and
macro-F1 fell off a cliff between the first two sweep points. Perturbation now
steps `magnitude * feature_std` along the sign of the direction to the centroid
and never overshoots it.

**Label encoding.** The CSVs are cp1252 and already contain corrupted bytes for
the web-attack separator, which surface as the three-character sequence
"i-1/2" rather than a single replacement character. Matching one spelling does
not work; any run of non-ASCII characters in a label is replaced instead.

## Known real-data behaviour that is not a bug

**Adversarial evasion is non-monotonic** between eps 0.002 and 0.01. Flows
displaced past a split threshold are often reassigned to a different attack
class rather than to benign, so strict evasion dips while macro-F1 keeps
falling. Averaging the sweep over several seeds would smooth it. Worth doing
before submission; the trend itself is unaffected.

**Degradation begins extremely early.** macro-F1 falls from 0.8867 to 0.5554 at
0.0005 standard deviations. This is a property of axis-aligned tree boundaries,
not an error.

**Only one identifier column is dropped.** The MachineLearningCSV distribution
already omits Flow ID, IPs and Timestamp; only Destination Port remains. The
leakage screen consequently flags nothing. GeneratedLabelledFlows.zip retains
those columns and would allow the leakage effect to be *measured* rather than
merely prevented -- a worthwhile extension.

## What to do next, in priority order

1. Average the adversarial sweep over 3-4 seeds to remove the non-monotonicity.
2. Run `daymatrix.py` and add the capture-day figure to the paper.
3. Add UNSW-NB15 for cross-dataset validation. `src/data.py` currently assumes
   the CIC-IDS2017 column layout.
4. Optional: the leakage experiment using GeneratedLabelledFlows.
