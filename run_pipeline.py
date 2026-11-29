"""Single-command orchestrator: Phases 1-6, then the pytest suite.

    python run_pipeline.py            # full rebuild + tests
    python run_pipeline.py --no-tests # rebuild only
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import data_prep, features, train_ml, evaluate, segmentation, economics  # noqa: E402
from src.config import METRICS, log  # noqa: E402


def main():
    t = time.time()
    if METRICS.exists():
        METRICS.unlink()  # metrics are rebuilt from scratch every run
    log(f"=== pipeline run {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    for name, mod in [("1 data prep", data_prep), ("2 features", features), ("3 train", train_ml),
                      ("4 evaluate", evaluate), ("5 segmentation", segmentation), ("6 economics + reports", economics)]:
        s = time.time()
        mod.main()
        log(f"[phase {name}] {time.time() - s:.1f}s")
    if "--no-tests" not in sys.argv:
        rc = subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_pipeline.py"], cwd=ROOT)
        log(f"pytest exit code {rc}")
        if rc:
            sys.exit(rc)
    log(f"pipeline finished in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
