"""
Central configuration for the SentinelAI pipeline.

Everything that affects a result lives here so a run is reproducible from one file.
"""
from pathlib import Path

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_RAW = ROOT / "data" / "raw"          # put the CIC-IDS2017 CSVs here
DATA_INTERIM = ROOT / "data" / "interim"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"

for _d in (DATA_RAW, DATA_INTERIM, OUTPUTS, FIGURES, TABLES):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
RANDOM_SEED = 42

# ----------------------------------------------------------------------
# Dataset schema
# ----------------------------------------------------------------------
LABEL_COL = "Label"
BENIGN_LABEL = "BENIGN"

# Identifier columns dropped before training.
#
# This is a methodological requirement, not a convenience. Keeping these lets a
# classifier memorise which hosts generated attacks during the capture window
# instead of learning what attacks look like -- the shortcut learning documented
# by Engelen et al. (IEEE SPW 2021) and described generally as a spurious
# correlation by Arp et al. (USENIX Security 2022).
#
# Matched case-insensitively and whitespace-insensitively, because the released
# CIC-IDS2017 CSVs have inconsistent column naming (leading spaces, mixed case).
IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Source IP", "Src IP",
    "Destination IP", "Dst IP",
    "Source Port", "Src Port",
    "Destination Port", "Dst Port",
    "Timestamp",
    "SimillarHTTP",            # artefact column present in some CIC releases
    "Unnamed: 0",
]

# CIC-IDS2017 was captured Mon 3 July to Fri 7 July 2017. The temporal-shift
# test trains on the earlier days and tests on the later ones, which is what
# makes it a shift test rather than a random shuffle across time.
TEMPORAL_TRAIN_DAYS = ["Monday", "Tuesday", "Wednesday"]
TEMPORAL_TEST_DAYS = ["Thursday", "Friday"]

# Attack classes withheld from training in the unfamiliar-attack test.
# Chosen to be well-populated enough that the resulting metric means something.
WITHHELD_ATTACK_CLASSES = ["Bot", "PortScan"]

# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
}

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
    "eval_metric": "mlogloss",
}

TEST_SIZE = 0.25

# ----------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------
# Equal-width bins for Expected Calibration Error.
# ECE is bin-count sensitive, so this value must be reported alongside any ECE
# figure. Guo et al. (ICML 2017) use 15; we follow that.
ECE_BINS = 15

# ----------------------------------------------------------------------
# Adversarial perturbation
# ----------------------------------------------------------------------
# Perturbation magnitudes swept, as a fraction of each feature's standard
# deviation. Reported as a curve rather than a single number so the shape of
# the degradation is visible.
#
# The low end is sampled densely on purpose. On real CIC-IDS2017 features the
# detector degrades almost entirely below eps = 0.01, so a sweep starting at
# 0.01 shows a cliff between the first two points and says nothing about where
# the boundary actually is. Tree ensembles have axis-aligned decision
# boundaries, and a displacement just past a split threshold flips the
# prediction, so this steepness is a real property worth characterising rather
# than an artefact to smooth over.
PERTURBATION_MAGNITUDES = [0.0, 0.0005, 0.001, 0.002, 0.005,
                           0.01, 0.02, 0.05, 0.10, 0.20, 0.40]

# The sweep is re-run under this many RNG seeds and averaged. The only source
# of run-to-run variation in the sweep is the Gaussian jitter added on top of
# the deterministic step toward the benign centroid (see stress.perturb) --
# everything else about a given magnitude is fixed. That jitter is enough to
# reassign a displaced flow to a different attack class rather than to benign
# near a split threshold, which produces the non-monotonic dip observed
# between eps=0.002 and eps=0.01 on real data. Averaging over seeds smooths
# that without hiding it: the per-seed runs are kept alongside the mean.
ADVERSARIAL_SWEEP_SEEDS = [RANDOM_SEED + i for i in range(4)]

# Features an attacker can plausibly influence by changing how they send
# traffic. Timing and volume are controllable; derived statistics and protocol
# flags largely are not. Matched as case-insensitive substrings.
#
# Constraining perturbation this way follows Merzouk et al. (2022), who show
# that perturbing feature vectors without regard for the structure of network
# data produces examples no attacker could actually transmit.
PERTURBABLE_FEATURE_HINTS = [
    "flow duration",
    "iat",                 # inter-arrival times: attacker controls pacing
    "packet length",
    "packet size",
    "pkt len",
    "bytes",
    "flow bytes",
    "flow packets",
    "active",
    "idle",
]

# Features that must stay non-negative after perturbation. Nearly all flow
# statistics are counts, durations or byte totals, so this is the default and
# the constraint is applied to every perturbable feature.
ENFORCE_NON_NEGATIVE = True

# ----------------------------------------------------------------------
# Explanation stability
# ----------------------------------------------------------------------
# Number of retraining rounds on resampled training data. Each round produces a
# feature ranking; agreement between rankings is the stability measure.
STABILITY_ROUNDS = 2

# Rows sampled for SHAP. TreeSHAP is exact but not free, and attribution
# rankings converge well before the full dataset is used.
SHAP_SAMPLE_SIZE = 500

# Top-k features compared when measuring ranking agreement.
STABILITY_TOP_K = 10

# ----------------------------------------------------------------------
# Evaluation conditions, in the order they appear in the reliability profile
# ----------------------------------------------------------------------
CONDITIONS = [
    "Conventional Benchmark",
    "Leakage-Aware Evaluation",
    "Distribution-Shift",
    "Unfamiliar-Attack",
    "Adversarial Robustness",
]
