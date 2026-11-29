"""Phase 6 — outreach economics: contact iff save_rate * expected_loss > call_cost."""
import numpy as np
import pandas as pd

from src.config import (SEGMENTS, SAVE_RATE, CALL_COST, SENS_SAVE_RATES, SENS_CALL_COSTS, update_metrics, log)


def queue_economics(expected_loss, save_rate, call_cost, labels=None):
    el = np.asarray(expected_loss, float)
    contact = save_rate * el > call_cost
    n = int(contact.sum())
    at_stake = float(el[contact].sum())
    cost = float(n * call_cost)
    saved = float(save_rate * at_stake)
    out = {"save_rate": save_rate, "call_cost": call_cost, "queue_size": n, "expected_loss_in_queue": at_stake,
           "outreach_cost": cost, "expected_saved_revenue": saved, "net_value": saved - cost,
           "roi": (saved - cost) / cost if cost else 0.0}
    if labels is not None and n:
        out["backtest_churners_in_queue"] = int(np.asarray(labels)[contact].sum())
        out["backtest_churn_rate_in_queue"] = float(np.asarray(labels)[contact].mean())
    return out


def main():
    log("Phase 6: economics started")
    S = pd.read_csv(SEGMENTS)
    base = queue_economics(S.expected_loss, SAVE_RATE, CALL_COST, S.label_d4)
    base["total_expected_loss_all_scored"] = float(S.expected_loss.sum())
    base["breakeven_expected_loss"] = CALL_COST / SAVE_RATE
    if base["queue_size"]:
        y = S.sort_values("p_churn", ascending=False).label_d4.to_numpy()
        # lift of the ROI queue itself (queue is ordered by expected_loss, not p_churn)
        q = S.sort_values("expected_loss", ascending=False).head(base["queue_size"])
        base["queue_lift"] = float(q.label_d4.mean() / S.label_d4.mean())
        base["lift_at_queue_depth_by_p"] = float(y[:base["queue_size"]].mean() / y.mean())
        base["queue_segment_mix"] = {k: int(v) for k, v in q.segment.value_counts().items()}
    sens = []
    for sr in SENS_SAVE_RATES:
        for cc in SENS_CALL_COSTS:
            e = queue_economics(S.expected_loss, sr, cc)
            sens.append({k: e[k] for k in ["save_rate", "call_cost", "queue_size", "outreach_cost",
                                           "expected_saved_revenue", "net_value"]})
    # frontier: net value as the queue deepens along the expected-loss ranking
    el = np.sort(S.expected_loss.to_numpy())[::-1]
    ks = list(range(25, 3001, 25))
    frontier = [{"k": k, "net_value": float(SAVE_RATE * el[:k].sum() - CALL_COST * k)} for k in ks]
    best = max(frontier, key=lambda r: r["net_value"])

    # A/B pilot design (sizes derived from the default queue)
    n_q = base["queue_size"]
    pilot = {"duration_days": 90, "holdout_share": 0.10, "treatment_n": int(round(n_q * 0.9)),
             "control_n": n_q - int(round(n_q * 0.9)),
             "primary_metric": "6-month churn (cancel or zero flights) treatment vs control",
             "kill_switch": "stop if treatment churn >= control churn at day 45 interim read, or cost per save > expected_loss"}
    update_metrics("economics", {"default": base, "sensitivity": sens, "frontier_best": best,
                                 "frontier": frontier, "ab_pilot": pilot})
    from src import reports
    reports.main()
    log(f"Phase 6 done: queue={base['queue_size']} net=${base['net_value']:,.0f}")


if __name__ == "__main__":
    main()
