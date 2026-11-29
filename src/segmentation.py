"""Phase 5 — CLV interrogation, forward-looking value and the 6-segment risk x value matrix."""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (PANEL, LOYALTY_CLEAN, TEST_SCORES, SEGMENTS, FIGURES, HIGH_RISK_N, WATCH_RISK_N,
                        update_metrics, log)
from src.plotstyle import plt, BLUE, ORANGE, RED, GRAY, TEXT2

SEGMENT_ACTIONS = {
    "priority_saves": "Call this week",
    "standard_saves": "Send personal email",
    "lowcost_nudges": "Automated nudge",
    "vip_watchlist": "Watch monthly",
    "watchlist": "Re-check next quarter",
    "healthy_base": "Leave alone",
}


def assign_segment(risk, value):
    if risk == "HIGH":
        return {"HIGH": "priority_saves", "MID": "standard_saves", "LOW": "lowcost_nudges"}[value]
    if risk == "WATCH":
        return "vip_watchlist" if value == "HIGH" else "watchlist"
    return "healthy_base"


def clv_interrogation(L, P):
    act = P.groupby("loyalty_number").agg(flights_1718=("flights", "sum"), distance_1718=("distance", "sum"),
                                          points_1718=("points_acc", "sum"))
    D = L.set_index("loyalty_number")[["clv", "loyalty_card", "salary", "education"]].join(act)
    out = {"n_members": int(len(D))}
    for col in ["flights_1718", "distance_1718", "points_1718"]:
        r, pr = stats.pearsonr(D.clv, D[col])
        rho, _ = stats.spearmanr(D.clv, D[col])
        out[f"pearson_clv_vs_{col}"] = float(r)
        out[f"pearson_p_{col}"] = float(pr)
        out[f"spearman_clv_vs_{col}"] = float(rho)
    out["median_clv_by_card"] = {k: float(v) for k, v in D.groupby("loyalty_card").clv.median().items()}
    out["mean_flights_by_card"] = {k: float(v) for k, v in D.groupby("loyalty_card").flights_1718.mean().items()}
    return out, D


def main():
    log("Phase 5: segmentation started")
    L = pd.read_csv(LOYALTY_CLEAN)
    P = pd.read_csv(PANEL)
    S = pd.read_csv(TEST_SCORES)
    clv_stats, D = clv_interrogation(L, P)

    S = S.merge(L[["loyalty_number", "clv", "city", "province", "loyalty_card", "education", "marital_status",
                   "gender"]], on="loyalty_number", how="left")
    d17 = P[(P.ym >= 201701) & (P.ym <= 201712)].groupby("loyalty_number").distance.sum()
    S["dist_predecay"] = S.loyalty_number.map(d17).fillna(0)
    S["annual_rate"] = S.clv / np.maximum(S.tenure_m / 12.0, 1.0)
    S["expected_loss"] = S.p_churn * S.annual_rate

    S["risk_rank"] = S.p_churn.rank(ascending=False, method="first").astype(int)
    S["risk_tier"] = np.where(S.risk_rank <= HIGH_RISK_N, "HIGH",
                              np.where(S.risk_rank <= HIGH_RISK_N + WATCH_RISK_N, "WATCH", "LOW"))
    S["value_tier"] = pd.qcut(S.dist_predecay.rank(method="first"), 3, labels=["LOW", "MID", "HIGH"]).astype(str)
    S["segment"] = [assign_segment(r, v) for r, v in zip(S.risk_tier, S.value_tier)]
    S["action"] = S.segment.map(SEGMENT_ACTIONS)
    S["clv_rank"] = S.clv.rank(ascending=False, method="first").astype(int)
    S["new_rank"] = S.expected_loss.rank(ascending=False, method="first").astype(int)

    rho, _ = stats.spearmanr(S.clv_rank, S.new_rank)
    top_new = set(S.loc[S.new_rank <= 500, "loyalty_number"])
    top_clv = set(S.loc[S.clv_rank <= 500, "loyalty_number"])
    missed = len(top_new - top_clv)
    # realised outcomes (backtest only) for each top-500 list
    churn_in_new = int(S.loc[S.new_rank <= 500, "label_d4"].sum())
    churn_in_clv = int(S.loc[S.clv_rank <= 500, "label_d4"].sum())

    seg = S.groupby("segment").agg(members=("loyalty_number", "size"), mean_p_churn=("p_churn", "mean"),
                                   expected_loss=("expected_loss", "sum"), annual_rate=("annual_rate", "sum"),
                                   median_dist_2017=("dist_predecay", "median"), median_clv=("clv", "median"),
                                   realised_churn_rate=("label_d4", "mean"), realised_churners=("label_d4", "sum"))
    seg["action"] = seg.index.map(SEGMENT_ACTIONS)
    seg = seg.reindex(list(SEGMENT_ACTIONS)).reset_index()

    # behavioural x demographic patterns in the scored base
    def profile(col):
        g = S.groupby(col).agg(members=("loyalty_number", "size"), mean_p=("p_churn", "mean"),
                               realised=("label_d4", "mean"), median_clv=("clv", "median"),
                               mean_fl_12m=("fl_12m", "mean"), loss_per_member=("expected_loss", "mean"))
        return {str(k): {kk: float(vv) for kk, vv in r.items()} for k, r in g.iterrows()}

    S["salary_band"] = pd.cut(S.salary, [0, 50000, 75000, 100000, 1e9], labels=["<50k", "50-75k", "75-100k", ">100k"]).astype(str)
    S.loc[S.salary.isna(), "salary_band"] = "missing (College)"
    S["redeemer"] = np.where(S.redeemer_12m == 1, "redeemed in last 12m", "no redemption")
    S["momentum"] = pd.cut(S.trend_3v3, [-1e9, -3, 2, 1e9], labels=["declining (<=-3)", "flat", "growing (>=3)"]).astype(str)
    profiles = {c: profile(c) for c in ["loyalty_card", "education", "marital_status", "salary_band", "redeemer", "momentum"]}

    cols = ["loyalty_number", "city", "province", "loyalty_card", "education", "marital_status", "gender", "salary",
            "clv", "tenure_m", "p_churn", "annual_rate", "expected_loss", "dist_predecay", "risk_rank", "risk_tier",
            "value_tier", "segment", "action", "clv_rank", "new_rank", "rec_last_flight_m", "longest_zero_run_12m",
            "trend_3v3", "trend_6v6", "fl_3m", "fl_6m", "fl_12m", "dist_12m", "redeemer_12m",
            "label_d4", "label_component"]
    S.sort_values("new_rank")[cols].to_csv(SEGMENTS, index=False)

    out = {"clv_interrogation": clv_stats,
           "scored_members": int(len(S)),
           "risk_tier_counts": {k: int(v) for k, v in S.risk_tier.value_counts().items()},
           "value_tier_counts": {k: int(v) for k, v in S.value_tier.value_counts().items()},
           "segment_counts": {k: int(v) for k, v in S.segment.value_counts().items()},
           "segment_table": seg.to_dict("records"),
           "total_expected_loss": float(S.expected_loss.sum()),
           "total_annual_rate": float(S.annual_rate.sum()),
           "spearman_clv_rank_vs_risk_rank": float(rho),
           "top500_by_money_at_risk_missed_by_clv_top500": int(missed),
           "top500_missed_pct": float(missed / 500),
           "backtest_churners_in_top500_money_at_risk": churn_in_new,
           "backtest_churners_in_top500_clv": churn_in_clv,
           "spearman_clv_vs_p_churn": float(stats.spearmanr(S.clv, S.p_churn)[0]),
           "profiles": profiles}
    update_metrics("segmentation", out)
    make_figures(D, S, clv_stats)
    log(f"Phase 5 done: rho(clv_rank,new_rank)={rho:.3f}, missed={missed}/500, segments={out['segment_counts']}")


def make_figures(D, S, cs):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    smp = D.sample(4000, random_state=42)
    axs[0].scatter(smp.clv / 1000, smp.flights_1718, s=8, alpha=0.35, color=BLUE, edgecolors="none")
    axs[0].set_xlabel("Historical CLV ($ thousands)"); axs[0].set_ylabel("Flights 2017–2018")
    axs[0].set_title(f"CLV vs flights  (r = {cs['pearson_clv_vs_flights_1718']:.3f})")
    axs[1].scatter(smp.clv / 1000, smp.distance_1718 / 1000, s=8, alpha=0.35, color=ORANGE, edgecolors="none")
    axs[1].set_xlabel("Historical CLV ($ thousands)"); axs[1].set_ylabel("Distance 2017–2018 (thousand km)")
    axs[1].set_title(f"CLV vs distance  (r = {cs['pearson_clv_vs_distance_1718']:.3f})")
    fig.suptitle("Historical CLV says nothing about current engagement (random 4,000 of 16,737 members)",
                 x=0.01, ha="left", fontsize=11, color=TEXT2)
    fig.savefig(FIGURES / "02_clv_vs_activity.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    other = S[S.new_rank > 500]
    top = S[S.new_rank <= 500]
    ax.scatter(other.clv_rank, other.new_rank, s=5, alpha=0.25, color=GRAY, edgecolors="none", label="other members")
    ax.scatter(top.clv_rank, top.new_rank, s=10, alpha=0.8, color=RED, edgecolors="none", label="top 500 by money at risk")
    ax.axvline(500, color=TEXT2, lw=1, ls=":")
    ax.text(600, len(S) * 0.97, "old CLV VIP list = left of line", fontsize=8, color=TEXT2, va="top")
    ax.set_xlabel("Rank by historical CLV (1 = highest)"); ax.set_ylabel("Rank by expected $ loss (1 = most at risk)")
    ax.set_title("Old CLV VIP rank vs money-at-risk rank")
    ax.legend(loc="upper right", markerscale=2, framealpha=0.9, frameon=True)
    fig.savefig(FIGURES / "07_clv_vs_money_at_risk.png"); plt.close(fig)


if __name__ == "__main__":
    main()
