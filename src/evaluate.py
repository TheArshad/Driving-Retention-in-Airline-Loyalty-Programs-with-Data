"""Phase 4 — out-of-time backtest on t0=201807, lift/gains, calibration, blind-spot audit, figures."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from src.config import (PANEL, LOYALTY_CLEAN, TEST_SCORES, MODEL_PATH, FIGURES, HIGH_RISK_N, WATCH_RISK_N,
                        load_metrics, update_metrics, log)
from src.features import FEATURES, build_features
from src.plotstyle import plt, BLUE, ORANGE, RED, GRAY, AQUA, TEXT2

RESCORE_T0 = 201810


def lift_at(y, p, k):
    o = np.argsort(-p, kind="stable")[:k]
    return float(y[o].mean() / y.mean())


def calibration_slope(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def gains_curve(y, p):
    o = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[o]) / y.sum()
    return np.arange(1, len(y) + 1), cum


def main():
    log("Phase 4: evaluation started")
    S = pd.read_csv(TEST_SCORES)
    L = pd.read_csv(LOYALTY_CLEAN)
    P = pd.read_csv(PANEL)
    y, p = S.label_d4.to_numpy(), S.p_churn.to_numpy()
    slope, intercept = calibration_slope(y, p)
    ev = {"n_scored": int(len(S)), "positives": int(y.sum()), "base_rate": float(y.mean()),
          "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
          "brier": float(brier_score_loss(y, p)), "brier_base_rate_only": float(brier_score_loss(y, np.full_like(p, y.mean()))),
          "mean_pred": float(p.mean()), "calibration_slope": slope, "calibration_intercept": intercept}
    for k in [100, 300, 500, 1000, 2000]:
        o = np.argsort(-p, kind="stable")[:k]
        ev[f"lift_top{k}"] = lift_at(y, p, k)
        ev[f"churners_in_top{k}"] = int(y[o].sum())
        ev[f"capture_top{k}"] = float(y[o].sum() / y.sum())

    # bootstrap CI for AUC and top-300 lift (honest uncertainty for a 319-positive test set)
    rng = np.random.default_rng(42)
    aucs, lifts = [], []
    for _ in range(500):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        aucs.append(roc_auc_score(y[i], p[i]))
        lifts.append(lift_at(y[i], p[i], 300))
    ev["roc_auc_ci95"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
    ev["lift_top300_ci95"] = [float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))]

    # subgroup capture by churn component
    S["rank"] = S.p_churn.rank(ascending=False, method="first").astype(int)
    sub = {}
    for comp in ["cancel", "dormant", "both"]:
        m = S.label_component == comp
        sub[comp] = {"n": int(m.sum()),
                     "captured_top500": int((m & (S["rank"] <= HIGH_RISK_N)).sum()),
                     "captured_top2000": int((m & (S["rank"] <= HIGH_RISK_N + WATCH_RISK_N)).sum()),
                     "auc_vs_nonchurners": float(roc_auc_score(np.r_[np.ones(m.sum()), np.zeros((S.label_d4 == 0).sum())],
                                                               np.r_[S.loc[m, "p_churn"], S.loc[S.label_d4 == 0, "p_churn"]]))}
        sub[comp]["capture_rate_top500"] = sub[comp]["captured_top500"] / max(sub[comp]["n"], 1)
        sub[comp]["capture_rate_top2000"] = sub[comp]["captured_top2000"] / max(sub[comp]["n"], 1)
    ev["subgroup_capture"] = sub

    # ---------- blind-spot audit: high-CLV abrupt stopper scored low ----------
    S = S.merge(L[["loyalty_number", "clv", "city", "loyalty_card", "cancellation_ym"]], on="loyalty_number")
    spring = P[(P.ym >= 201803) & (P.ym <= 201806)].groupby("loyalty_number")["flights"].sum()
    S["spring2018_flights"] = S.loyalty_number.map(spring).fillna(0)
    stoppers = S[(S.label_component.isin(["dormant", "both"])) & (S["rank"] > HIGH_RISK_N + WATCH_RISK_N)
                 & (S.spring2018_flights >= 4)]
    blind = {"abrupt_stopper_definition": "churned via zero flights Jul-Dec 2018, flew >=4 times Mar-Jun 2018, "
                                          "ranked outside the top 2,000 in July",
             "n_abrupt_stoppers_missed": int(len(stoppers)),
             "n_silent_churners": int(S.label_component.isin(["dormant", "both"]).sum())}
    has_112142 = bool((S.loyalty_number == 112142).any())
    blind["member_112142_in_scored_base"] = has_112142
    if has_112142:
        r = S[S.loyalty_number == 112142].iloc[0]
        blind["member_112142"] = {"rank": int(r["rank"]), "p_churn": float(r.p_churn), "label": r.label_component,
                                  "clv": float(r.clv)}
    # prefer a silent (still-enrolled) stopper so the October re-score can be demonstrated
    ex = stoppers.sort_values(["label_component", "clv"], key=lambda c: c.map({"dormant": 0, "both": 1}) if c.name == "label_component" else -c).head(1)
    if len(ex):
        e = ex.iloc[0]
        hist = P[(P.loyalty_number == e.loyalty_number)].sort_values("ym")
        blind["example"] = {"loyalty_number": int(e.loyalty_number), "clv": float(e.clv), "city": e.city,
                            "loyalty_card": e.loyalty_card, "p_churn_jul2018": float(e.p_churn),
                            "rank_jul2018": int(e["rank"]), "label_component": e.label_component,
                            "fl_12m": int(e.fl_12m), "spring2018_flights": int(e.spring2018_flights),
                            "flights_by_month_2018": {int(k): int(v) for k, v in hist[hist.ym >= 201801].set_index("ym").flights.items()}}

    # ---------- mitigation: quarterly re-score in October 2018 (features use ym < 201810 only) ----------
    model = joblib.load(MODEL_PATH)
    Xo = build_features(P[P.ym < RESCORE_T0], L, RESCORE_T0)
    base = Xo[Xo.loyalty_number.isin(S.loyalty_number)].copy()
    # members still on the books in October (not cancelled before Oct)
    alive = S[(S.cancellation_ym.isna()) | (S.cancellation_ym >= RESCORE_T0)].loyalty_number
    base = base[base.loyalty_number.isin(alive)].reset_index(drop=True)
    base["p_oct"] = model.predict_proba(base[FEATURES])[:, 1]
    base["rank_oct"] = base.p_oct.rank(ascending=False, method="first").astype(int)
    st = stoppers[stoppers.loyalty_number.isin(base.loyalty_number)].merge(base[["loyalty_number", "p_oct", "rank_oct"]], on="loyalty_number")
    blind["october_rescore"] = {
        "rescore_t0": RESCORE_T0, "members_rescored": int(len(base)),
        "abrupt_stoppers_still_enrolled": int(len(st)),
        "abrupt_stoppers_in_top2000_oct": int((st.rank_oct <= HIGH_RISK_N + WATCH_RISK_N).sum()),
        "abrupt_stoppers_in_top500_oct": int((st.rank_oct <= HIGH_RISK_N).sum()),
        "median_rank_jul": float(st["rank"].median()) if len(st) else None,
        "median_rank_oct": float(st.rank_oct.median()) if len(st) else None,
    }
    if len(ex) and int(ex.iloc[0].loyalty_number) in set(base.loyalty_number):
        b = base[base.loyalty_number == int(ex.iloc[0].loyalty_number)].iloc[0]
        blind["example"]["p_churn_oct2018"] = float(b.p_oct)
        blind["example"]["rank_oct2018"] = int(b.rank_oct)
    if has_112142 and 112142 in set(base.loyalty_number):
        b = base[base.loyalty_number == 112142].iloc[0]
        blind["member_112142"].update({"p_churn_oct2018": float(b.p_oct), "rank_oct2018": int(b.rank_oct)})
    ev["blind_spot"] = blind
    S[["loyalty_number", "rank"]].to_csv(TEST_SCORES.with_name("test_ranks_201807.csv"), index=False)
    update_metrics("evaluation", ev)
    make_figures(P, S, y, p, load_metrics())
    log(f"Phase 4 done: AUC={ev['roc_auc']:.4f} lift300={ev['lift_top300']:.2f} blind={blind.get('example', {}).get('loyalty_number')}")


def make_figures(P, S, y, p, M):
    # 01 seasonality
    m = P.groupby("ym").agg(flights=("flights", "sum")).reset_index()
    labels = [f"{str(v)[:4]}-{str(v)[4:]}" for v in m.ym]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(range(len(m)), m.flights / 1000, color=BLUE, marker="o", markersize=4)
    ax.axvline(labels.index("2018-07"), color=GRAY, ls="--", lw=1)
    ax.text(labels.index("2018-07") + 0.2, ax.get_ylim()[1] * 0.97, "scoring cutoff 201807", color=TEXT2, va="top", fontsize=9)
    ax.set_xticks(range(0, len(m), 2), labels[::2], rotation=45, ha="right")
    ax.set_ylabel("Flights booked (thousands)")
    ax.set_title("Strong seasonality: summer & December peaks, Q1 trough")
    fig.savefig(FIGURES / "01_seasonality_flights.png"); plt.close(fig)

    # 03 leak experiment
    lk = M["modeling"]["leak_experiment"]
    names = {"honest": "Honest model\n(features < t0)", "leak_offbyone_t0_month": "Off-by-one bug\n(+ flights in month t0)",
             "leak_future_6m_flights": "Blatant leak\n(+ future 6m flights)"}
    keys = list(names)
    vals = [lk[k]["roc_auc"] for k in keys]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar([names[k] for k in keys], vals, color=[BLUE, ORANGE, RED], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.axhline(0.5, color=GRAY, lw=1, ls=":")
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("Out-of-time ROC-AUC (Jul–Dec 2018)")
    ax.set_title("What leakage looks like: same model, contaminated inputs")
    fig.savefig(FIGURES / "03_leak_experiment_auc.png"); plt.close(fig)

    # 04 calibration (equal-frequency deciles)
    df = pd.DataFrame({"y": y, "p": p})
    df["b"] = pd.qcut(df.p.rank(method="first"), 10, labels=False)
    g = df.groupby("b").agg(y=("y", "mean"), p=("p", "mean"))
    fig, ax = plt.subplots(figsize=(5, 4.6))
    mx = max(g.p.max(), g.y.max()) * 1.1
    ax.plot([0, mx], [0, mx], color=GRAY, ls="--", lw=1, label="perfect calibration")
    ax.plot(g.p, g.y, color=BLUE, marker="o", markersize=6, label="model (deciles)")
    ax.set_xlabel("Mean predicted churn probability"); ax.set_ylabel("Observed churn rate")
    ax.set_title("Reliability curve, t0 = 201807")
    ax.legend(loc="upper left")
    fig.savefig(FIGURES / "04_calibration_curve.png"); plt.close(fig)

    # 05 permutation importance
    imp = pd.DataFrame(M["modeling"]["permutation_importance"]).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.feature, imp.importance_mean, xerr=imp.importance_std, color=BLUE, height=0.6,
            error_kw={"ecolor": GRAY, "lw": 1})
    ax.set_xlabel("Drop in ROC-AUC when shuffled (permutation importance)")
    ax.set_title("What drives the churn score (top 15 features)")
    fig.savefig(FIGURES / "05_feature_importance.png"); plt.close(fig)

    # 06 cumulative gains + lift
    n, cum = gains_curve(y, p)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    ax.plot(n, cum * 100, color=BLUE, label="model")
    ax.plot([0, len(y)], [0, 100], color=GRAY, ls="--", lw=1, label="random outreach")
    for k in [300, 2000]:
        ax.axvline(k, color=TEXT2, lw=0.8, ls=":")
        ax.annotate(f"top {k:,}: {cum[k-1]*100:.0f}% of churners", (k, cum[k-1] * 100), xytext=(k + 1500, cum[k-1] * 100 - (12 if k == 2000 else 4)),
                    fontsize=8, color=TEXT2, arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.8})
    ax.set_xlabel("Members contacted (ranked by p_churn)"); ax.set_ylabel("% of Jul–Dec 2018 churners reached")
    ax.set_title("Cumulative gains"); ax.legend(loc="lower right")
    ax = axs[1]
    ks = np.arange(50, 3001, 50)
    ax.plot(ks, [lift_at(y, p, k) for k in ks], color=ORANGE)
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.set_xlabel("Queue depth (top-k)"); ax.set_ylabel("Lift vs base rate (×)")
    ax.set_title("Lift by queue depth")
    fig.savefig(FIGURES / "06_lift_gains_curve.png"); plt.close(fig)


if __name__ == "__main__":
    main()
