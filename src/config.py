"""Central configuration: paths, cutoffs, seeds and economic defaults."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

LOYALTY_RAW = RAW / "Customer Loyalty History.csv"
FLIGHT_RAW = RAW / "Customer Flight Activity.csv"
CALENDAR_RAW = RAW / "Calendar.csv"

LOYALTY_CLEAN = PROCESSED / "loyalty_clean.csv"
PANEL = PROCESSED / "panel.csv"
MODEL_TABLE = PROCESSED / "model_table.csv"
SEGMENTS = PROCESSED / "segments_201807.csv"
TEST_SCORES = PROCESSED / "test_scores_201807.csv"

MODEL_PATH = MODELS / "churn_gb_model.joblib"
FEATURE_LIST = MODELS / "feature_list.json"
METRICS = MODELS / "metrics.json"

RANDOM_STATE = 42
# All cutoffs materialised in model_table.csv
CUTOFFS = [201707, 201710, 201801, 201804, 201807]
# Deployable training cutoffs: every outcome window ends <= 201806, i.e. fully observed
# before the 201807 scoring date.
TRAIN_CUTOFFS = [201707, 201710, 201801]
# Spec comparison setup whose 201804 outcome window (Apr-Sep 2018) overlaps the test window
OVERLAP_CUTOFFS = [201801, 201804]
TEST_CUTOFF = 201807
OBS_MONTHS = 12        # trailing observation window (strictly < t0)
HORIZON = 6            # outcome window [t0, t0+5]

# Risk x value matrix
HIGH_RISK_N = 500
WATCH_RISK_N = 1500

# Outreach economics defaults
SAVE_RATE = 0.05
CALL_COST = 15.0
SENS_SAVE_RATES = [0.05, 0.08, 0.10, 0.15]
SENS_CALL_COSTS = [10, 15, 25, 35]

for p in (PROCESSED, MODELS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)


def ym_add(ym: int, k: int) -> int:
    """Add k months to an integer yyyymm."""
    y, m = divmod(ym, 100)
    idx = y * 12 + (m - 1) + k
    return (idx // 12) * 100 + idx % 12 + 1


def load_metrics() -> dict:
    if METRICS.exists():
        return json.loads(METRICS.read_text())
    return {}


def update_metrics(section: str, payload: dict) -> None:
    m = load_metrics()
    m[section] = payload
    METRICS.write_text(json.dumps(m, indent=2, default=float))


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(ROOT / "BUILD_LOG.md", "a") as f:
        f.write(f"- {msg}\n")
