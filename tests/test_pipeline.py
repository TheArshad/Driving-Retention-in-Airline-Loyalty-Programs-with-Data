"""Pipeline verification: data quality, zero-leakage, model artifacts, segmentation, ROI math, app boot."""
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import (PANEL, LOYALTY_CLEAN, SEGMENTS, MODEL_PATH, FEATURE_LIST, METRICS, MODEL_TABLE,  # noqa: E402
                        SAVE_RATE, CALL_COST)
from src.features import FEATURES, build_features  # noqa: E402
from src.economics import queue_economics  # noqa: E402

# Regression floors for the honest model. They sit below the measured values with room for
# legitimate re-tuning; they are NOT the brief's aspirational 0.70 / 7.5x targets, which the
# leak-free model does not reach (see reports/02_ml_modeling_report.md section 4).
MIN_AUC = 0.66
MIN_LIFT300 = 5.5


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(PANEL)


@pytest.fixture(scope="module")
def loyalty():
    return pd.read_csv(LOYALTY_CLEAN)


@pytest.fixture(scope="module")
def metrics():
    return json.loads(METRICS.read_text())


# ---------- data quality ----------
def test_panel_grain(panel):
    assert len(panel) == 389_065
    assert panel.shape[1] == 12
    assert panel.duplicated(["loyalty_number", "ym"]).sum() == 0
    assert panel.isna().sum().sum() == 0
    assert panel.loyalty_number.nunique() == 16_737


def test_no_post_cancellation_flights(panel):
    assert panel.loc[panel.post_cancellation, "flights"].sum() == 0


def test_aggregation_preserves_flights(panel):
    raw = pd.read_csv(ROOT / "data/raw/Customer Flight Activity.csv", encoding="utf-8-sig")
    assert panel.flights.sum() == raw["Total Flights"].sum()


def test_salary_cleaning(loyalty):
    assert (loyalty.salary.dropna() > 0).all()
    assert loyalty.salary_negative_flag.sum() == 20
    assert loyalty.loc[loyalty.education == "College", "salary"].isna().all()


# ---------- zero leakage ----------
def test_features_ignore_future_rows(panel, loyalty):
    """Scramble every flight record at ym >= 201807; 201807 features must not change."""
    t0 = 201807
    base = build_features(panel[panel.ym < t0], loyalty, t0)
    rng = np.random.default_rng(0)
    pert = panel.copy()
    fut = pert.ym >= t0
    for c in ["flights", "distance", "points_acc", "points_red", "dollar_red"]:
        pert.loc[fut, c] = rng.integers(0, 50, fut.sum())
    # also inject brand-new future rows
    extra = pert[fut].head(1000).copy()
    extra["flights"] = 99
    pert = pd.concat([pert, extra])
    after = build_features(pert[pert.ym < t0], loyalty, t0)
    pd.testing.assert_frame_equal(base, after)


def test_build_features_rejects_untruncated_panel(panel, loyalty):
    with pytest.raises(AssertionError):
        build_features(panel, loyalty, 201807)


def test_scored_population():
    mt = pd.read_csv(MODEL_TABLE)
    te = mt[mt.t0 == 201807]
    assert len(te) == 12_170
    assert te.label_d4.sum() == 319


def test_training_labels_observable_before_test_cutoff(metrics):
    from src.config import TRAIN_CUTOFFS, ym_add, HORIZON
    assert max(ym_add(t, HORIZON - 1) for t in TRAIN_CUTOFFS) < 201807
    assert metrics["modeling"]["training_setups"]["deployable_201707_201710_201801"]["deployable_at_201807"]


# ---------- model ----------
def test_model_artifacts(metrics):
    model = joblib.load(MODEL_PATH)
    feats = json.loads(FEATURE_LIST.read_text())
    assert feats == FEATURES
    seg = pd.read_csv(SEGMENTS)
    mt = pd.read_csv(MODEL_TABLE)
    te = mt[mt.t0 == 201807]
    p = model.predict_proba(te[feats])[:, 1]
    assert np.isclose(p.mean(), metrics["evaluation"]["mean_pred"], atol=1e-9)
    assert len(seg) == len(te)


def test_metric_floors(metrics):
    ev = metrics["evaluation"]
    assert ev["roc_auc"] >= MIN_AUC
    assert ev["lift_top300"] >= MIN_LIFT300
    # calibrated: mean predicted within 25% of the observed base rate
    assert abs(ev["mean_pred"] - ev["base_rate"]) / ev["base_rate"] < 0.25


def test_leak_experiment_is_inflated(metrics):
    lk = metrics["modeling"]["leak_experiment"]
    assert lk["leak_future_6m_flights"]["roc_auc"] > lk["honest"]["roc_auc"] + 0.15
    assert lk["leak_offbyone_t0_month"]["roc_auc"] > lk["honest"]["roc_auc"]


# ---------- segmentation ----------
def test_segments():
    s = pd.read_csv(SEGMENTS)
    assert len(s) == 12_170
    assert np.allclose(s.expected_loss, s.p_churn * s.annual_rate)
    assert np.allclose(s.annual_rate, s.clv / np.maximum(s.tenure_m / 12, 1))
    assert s.risk_tier.value_counts().to_dict() == {"LOW": 10_170, "WATCH": 1_500, "HIGH": 500}
    assert set(s.segment) == {"priority_saves", "standard_saves", "lowcost_nudges", "vip_watchlist", "watchlist", "healthy_base"}
    assert (s.loc[s.risk_tier == "LOW", "segment"] == "healthy_base").all()


# ---------- ROI math ----------
def test_roi_rule(metrics):
    s = pd.read_csv(SEGMENTS)
    e = queue_economics(s.expected_loss, SAVE_RATE, CALL_COST)
    mask = SAVE_RATE * s.expected_loss > CALL_COST
    assert e["queue_size"] == mask.sum()
    assert np.isclose(e["net_value"], SAVE_RATE * s.expected_loss[mask].sum() - CALL_COST * mask.sum())
    assert e["queue_size"] == metrics["economics"]["default"]["queue_size"]
    toy = queue_economics([1000, 100, 400], 0.05, 15)
    assert toy["queue_size"] == 2 and np.isclose(toy["net_value"], 0.05 * 1400 - 30)


# ---------- reports match metrics ----------
def test_reports_use_current_metrics(metrics):
    txt = (ROOT / "reports/02_ml_modeling_report.md").read_text()
    assert f"{metrics['evaluation']['roc_auc']:.3f}" in txt
    readme = (ROOT / "README.md").read_text()
    assert f"{metrics['evaluation']['roc_auc']:.3f}" in readme
    assert f"{metrics['economics']['default']['queue_size']:,}" in readme


# ---------- Streamlit ----------
def test_streamlit_script_compiles():
    import py_compile
    py_compile.compile(str(ROOT / "app/retention_console.py"), doraise=True)


def test_streamlit_app_runs_all_tabs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/retention_console.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 3
    assert len(at.metric) >= 10 and len(at.dataframe) == 2
    at.sidebar.slider[0].set_value(12).run()
    at.sidebar.slider[1].set_value(30).run()
    assert not at.exception


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_streamlit_headless_boot():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app/retention_console.py"),
                             "--server.headless", "true", "--server.port", str(port)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        ok = False
        for _ in range(60):
            time.sleep(1)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                    ok = r.read().decode().strip() == "ok"
                    if ok:
                        break
            except Exception:
                if proc.poll() is not None:
                    break
        assert ok, "streamlit did not become healthy"
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=20)
    assert "Traceback" not in out, out
