"""Phase 2 — leak-free multi-cutoff features and composite (D4) churn labels.

Design rule: `build_features` receives the panel already truncated to ym < t0, so no
post-cutoff value can physically reach a feature. Labels are built by a separate
function that is the only place allowed to look at ym >= t0.
"""
import numpy as np
import pandas as pd

from src.config import (LOYALTY_CLEAN, PANEL, MODEL_TABLE, CUTOFFS, OBS_MONTHS, HORIZON,
                        ym_add, update_metrics, log)

FEATURES = [
    # recency & silence
    "rec_last_flight_m", "longest_zero_run_12m", "had_gap3_hist", "active_m_12m",
    # frequency, distance, momentum
    "fl_3m", "fl_6m", "fl_12m", "dist_12m", "trend_3v3", "trend_6v6", "vol_12m", "avg_dist_per_flight_12m",
    # loyalty / redemption
    "bonus_m_12m", "red_pts_12m", "redeemer_12m", "red_ratio_12m", "tenure_m",
    # profile
    "card_nova", "card_aurora", "female", "edu_college", "edu_doctor", "edu_master", "edu_hsbelow",
    "salary", "mar_single", "mar_divorced", "prov_on", "prov_bc", "prov_qc",
]


def _month_seq(end_exclusive: int, n: int) -> list[int]:
    return [ym_add(end_exclusive, -k) for k in range(n, 0, -1)]  # oldest -> newest


def _longest_zero_run(mat: np.ndarray) -> np.ndarray:
    best = np.zeros(mat.shape[0], dtype=int)
    cur = np.zeros(mat.shape[0], dtype=int)
    for j in range(mat.shape[1]):
        cur = np.where(mat[:, j] == 0, cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def build_features(panel_pre: pd.DataFrame, loyalty: pd.DataFrame, t0: int) -> pd.DataFrame:
    """Features for every member in `loyalty`, using ONLY panel rows with ym < t0."""
    assert panel_pre["ym"].max() < t0 if len(panel_pre) else True, "panel_pre must be truncated to ym < t0"
    members = loyalty["loyalty_number"].values
    hist_months = sorted(m for m in panel_pre["ym"].unique() if m < t0)
    obs = _month_seq(t0, OBS_MONTHS)

    def grid(col, months):
        g = panel_pre.pivot_table(index="loyalty_number", columns="ym", values=col, aggfunc="sum")
        return g.reindex(index=members, columns=months).fillna(0).to_numpy(float)

    fl = grid("flights", obs)
    dist = grid("distance", obs)
    pts = grid("points_acc", obs)
    red = grid("points_red", obs)
    fl_hist = grid("flights", hist_months) if hist_months else np.zeros((len(members), 0))

    X = pd.DataFrame({"loyalty_number": members, "t0": t0, "history_months": len(hist_months)})
    # recency: months since last flight anywhere in pre-cutoff history (1 = flew in t0-1)
    if fl_hist.shape[1]:
        flown = fl_hist > 0
        last_idx = np.where(flown.any(1), fl_hist.shape[1] - 1 - np.argmax(flown[:, ::-1], axis=1), -1)
        rec = np.where(last_idx >= 0, fl_hist.shape[1] - last_idx, fl_hist.shape[1] + 1)
    else:
        rec = np.full(len(members), 1)
    X["rec_last_flight_m"] = rec
    X["longest_zero_run_12m"] = _longest_zero_run(fl)
    X["had_gap3_hist"] = (_longest_zero_run(fl_hist) >= 3).astype(int) if fl_hist.shape[1] else 0
    X["active_m_12m"] = (fl > 0).sum(1)
    X["fl_3m"] = fl[:, -3:].sum(1)
    X["fl_6m"] = fl[:, -6:].sum(1)
    X["fl_12m"] = fl.sum(1)
    X["dist_12m"] = dist.sum(1)
    X["trend_3v3"] = fl[:, -3:].sum(1) - fl[:, -6:-3].sum(1)
    X["trend_6v6"] = fl[:, -6:].sum(1) - fl[:, :-6].sum(1)
    X["vol_12m"] = fl.std(1)
    X["avg_dist_per_flight_12m"] = np.where(X["fl_12m"] > 0, X["dist_12m"] / X["fl_12m"].replace(0, 1), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(dist > 0, pts / dist, 0)
    X["bonus_m_12m"] = (ratio > 1.01).sum(1)
    X["red_pts_12m"] = red.sum(1)
    X["redeemer_12m"] = (X["red_pts_12m"] > 0).astype(int)
    X["red_ratio_12m"] = np.where(pts.sum(1) > 0, red.sum(1) / np.maximum(pts.sum(1), 1), 0)

    Lm = loyalty.set_index("loyalty_number").loc[members]
    ey, em = divmod(Lm["enrollment_ym"].to_numpy(int), 100)
    ty, tm = divmod(t0, 100)
    X["tenure_m"] = (ty * 12 + tm) - (ey * 12 + em)
    X["card_nova"] = (Lm["loyalty_card"] == "Nova").to_numpy(int)
    X["card_aurora"] = (Lm["loyalty_card"] == "Aurora").to_numpy(int)
    X["female"] = (Lm["gender"] == "Female").to_numpy(int)
    X["edu_college"] = (Lm["education"] == "College").to_numpy(int)
    X["edu_doctor"] = (Lm["education"] == "Doctor").to_numpy(int)
    X["edu_master"] = (Lm["education"] == "Master").to_numpy(int)
    X["edu_hsbelow"] = (Lm["education"] == "High School or Below").to_numpy(int)
    X["salary"] = Lm["salary"].to_numpy(float)
    X["mar_single"] = (Lm["marital_status"] == "Single").to_numpy(int)
    X["mar_divorced"] = (Lm["marital_status"] == "Divorced").to_numpy(int)
    X["prov_on"] = (Lm["province"] == "Ontario").to_numpy(int)
    X["prov_bc"] = (Lm["province"] == "British Columbia").to_numpy(int)
    X["prov_qc"] = (Lm["province"] == "Quebec").to_numpy(int)
    return X


def eligibility(loyalty: pd.DataFrame, feats: pd.DataFrame, t0: int) -> pd.DataFrame:
    L = loyalty.set_index("loyalty_number").loc[feats["loyalty_number"]]
    enrolled = (L["enrollment_ym"] < t0).to_numpy()
    not_cancelled = (L["cancellation_ym"].isna() | (L["cancellation_ym"] >= t0)).to_numpy()
    promo = (L["is_promo_2018"] == 1).to_numpy()
    flew_12m = (feats["fl_12m"] > 0).to_numpy()
    return pd.DataFrame({
        "loyalty_number": feats["loyalty_number"].values,
        "base_active": enrolled & not_cancelled,
        "promo": promo,
        "dormant_winback": enrolled & not_cancelled & ~promo & ~flew_12m,
        "eligible": enrolled & not_cancelled & ~promo & flew_12m,
    })


def build_labels(panel: pd.DataFrame, loyalty: pd.DataFrame, members, t0: int) -> pd.DataFrame:
    """The ONLY function that reads ym >= t0. Outcome window [t0, t0+5]."""
    end = ym_add(t0, HORIZON - 1)
    win = panel[(panel.ym >= t0) & (panel.ym <= end)]
    fut = win.groupby("loyalty_number")["flights"].sum().reindex(members).fillna(0)
    L = loyalty.set_index("loyalty_number").loc[members]
    cancel = L["cancellation_ym"].between(t0, end).to_numpy()
    zero = (fut.to_numpy() == 0)
    comp = np.select([cancel & zero, cancel, zero], ["both", "cancel", "dormant"], "none")
    return pd.DataFrame({"loyalty_number": members, "future_flights_6m": fut.values,
                         "label_component": comp, "label_d4": (comp != "none").astype(int)})


def main():
    log("Phase 2: feature building started")
    L = pd.read_csv(LOYALTY_CLEAN)
    P = pd.read_csv(PANEL)
    tables, stats = [], {}
    for t0 in CUTOFFS:
        X = build_features(P[P.ym < t0], L, t0)
        E = eligibility(L, X, t0)
        X = X[E["eligible"].values].reset_index(drop=True)
        Y = build_labels(P, L, X["loyalty_number"].values, t0)
        T = X.merge(Y, on="loyalty_number")
        tables.append(T)
        s = {"base_active_members": int(E.base_active.sum()),
             "promo_excluded": int((E.base_active & E.promo).sum()),
             "dormant_winback_excluded": int(E.dormant_winback.sum()),
             "scored_members": int(len(T)), "positives": int(T.label_d4.sum()),
             "base_rate": float(T.label_d4.mean()),
             "components": {k: int(v) for k, v in T.label_component.value_counts().items()}}
        stats[str(t0)] = s
        log(f"  t0={t0}: {s}")
    MT = pd.concat(tables, ignore_index=True)
    MT.to_csv(MODEL_TABLE, index=False)
    update_metrics("cohorts", stats)
    log(f"Phase 2 done: model_table {MT.shape}")


if __name__ == "__main__":
    main()
