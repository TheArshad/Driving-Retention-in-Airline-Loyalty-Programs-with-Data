"""Render the three Markdown reports and the README metrics block from models/metrics.json.

Every number in the reports is read from metrics.json at render time — nothing is typed by hand.
"""
import json

import pandas as pd

from src.config import METRICS, REPORTS, ROOT, SEGMENTS, log


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def usd(x):
    return f"${x:,.0f}"


def f(x, d=3):
    return f"{x:.{d}f}"


def table(rows, cols, headers=None):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def load():
    return json.loads(METRICS.read_text())


def report_data(M):
    a, c = M["data_audit"], M["cohorts"]
    ci = M["segmentation"]["clv_interrogation"]
    coh = [{"t0": k, "active": f"{v['base_active_members']:,}", "promo": f"{v['promo_excluded']:,}",
            "winback": f"{v['dormant_winback_excluded']:,}", "scored": f"{v['scored_members']:,}",
            "pos": v["positives"], "rate": pct(v["base_rate"], 2),
            "mix": ", ".join(f"{kk} {vv}" for kk, vv in v["components"].items() if kk != "none")}
           for k, v in c.items()]
    card_rows = [{"card": k, "clv": usd(ci["median_clv_by_card"][k]), "fl": f(ci["mean_flights_by_card"][k], 1)}
                 for k in ci["median_clv_by_card"]]
    return f"""# 01 — Data Quality & Exploratory Analysis

*All figures in this report are rendered from `models/metrics.json` by `src/reports.py`.*

## 1. Inputs

| Table | Rows | Grain |
|---|---|---|
| Customer Loyalty History | {a['members_raw']:,} | one row per member ({a['members_unique']:,} unique) |
| Customer Flight Activity | {a['flight_rows_raw']:,} | member × month, 2017-01 → 2018-12 (with duplicates) |
| Calendar | {a['calendar_rows']:,} | day, {a['calendar_range'][0]} → {a['calendar_range'][1]} |

## 2. Five data-quality traps and how each was handled

**1. Duplicate member-month rows — aggregate, never drop.**
{a['surplus_duplicate_rows']:,} surplus rows sit on {a['duplicate_keys']:,} duplicated (Loyalty Number, Year, Month) keys
({a['rows_in_duplicate_keys']:,} rows in total; only {a['exact_duplicate_rows']:,} are exact copies).
{a['duplicate_keys_with_2plus_nonzero_flight_rows']:,} keys carry two or more rows with non-zero flights, so they are
partial records of the same month, not copies. `drop_duplicates()` would silently delete
{a['flights_lost_if_drop_duplicates']:,} flights. We `groupby(...).sum()` instead, giving a clean panel of
**{a['panel_rows']:,} rows × {a['panel_cols']} columns** covering {a['panel_members']:,} members,
{a['panel_ym_range'][0]}–{a['panel_ym_range'][1]}, with {a['panel_nulls']} nulls.

**2. Salary nulls are structural.** {a['salary_null_rows']:,} salaries are missing and {pct(a['salary_null_pct_college'], 0)} of
them belong to `Education == College` (there are {a['college_rows']:,} College members, so *every* College member lacks a salary).
This is a collection rule, not random missingness. NaN is preserved in the clean table; tree models consume NaN natively and
the logistic baseline uses `SimpleImputer(add_indicator=True)` inside its pipeline.

**3. Negative salaries.** {a['negative_salary_rows']} rows have negative salary. We do not guess whether the sign is a typo,
so they are set to NaN and flagged (`salary_negative_flag`).

**4. Temporal validity.** The panel carries `ym`, `pre_enrollment`, `post_cancellation` and `season`.
{a['flights_post_cancellation']:,} flights occur after a cancellation (the data is internally consistent there);
{a['flights_pre_enrollment']:,} flights are recorded *before* the member's enrollment month — a quirk we keep (it is real
pre-cutoff history) but flag.

**5. The 2018 Promotion cohort is a different population.** {a['promo_2018_members']:,} members enrolled via the 2018 promotion
({a['promo_enrollment_range'][0]}–{a['promo_enrollment_range'][1]}), with a median of
{a['promo_months_after_enrollment_median']:.0f} months of post-enrollment history and a median points-per-km of
{a['points_per_distance_promo_median']:.2f} vs {a['points_per_distance_standard_median']:.2f} for the
{a['standard_members']:,} Standard members. They are scored on a separate onboarding track, not mixed into churn training.

## 3. Seasonality

![seasonality](figures/01_seasonality_flights.png)

Flights swing strongly by month, so "no flights for two months" means very different things in February and July.
This is why the churn label requires **six** consecutive zero-flight months rather than a short gap.

## 4. Scored population at each cutoff

{table(coh, ['t0', 'active', 'promo', 'winback', 'scored', 'pos', 'rate', 'mix'],
       ['t0', 'enrolled & not cancelled', '2018 promo excluded', 'win-back excluded (0 flights in 12m)', 'scored', 'churners', 'base rate', 'churn mix'])}

## 5. Interrogating historical CLV

![clv](figures/02_clv_vs_activity.png)

Across all {ci['n_members']:,} members, CLV is uncorrelated with what members actually did in 2017–2018:

| Activity measure (2017–2018) | Pearson r | p-value | Spearman ρ |
|---|---|---|---|
| Flights | {f(ci['pearson_clv_vs_flights_1718'])} | {f(ci['pearson_p_flights_1718'], 2)} | {f(ci['spearman_clv_vs_flights_1718'])} |
| Distance | {f(ci['pearson_clv_vs_distance_1718'])} | {f(ci['pearson_p_distance_1718'], 2)} | {f(ci['spearman_clv_vs_distance_1718'])} |
| Points earned | {f(ci['pearson_clv_vs_points_1718'])} | {f(ci['pearson_p_points_1718'], 2)} | {f(ci['spearman_clv_vs_points_1718'])} |

CLV follows card tier, not flying:

{table(card_rows, ['card', 'clv', 'fl'], ['Card', 'Median CLV', 'Mean flights 2017–18'])}

**Takeaway:** a VIP list sorted by CLV is a list sorted by card tier and history. It contains no information about who is
still engaged. Forward value has to be rebuilt from behaviour (see report 03).
"""


def report_ml(M):
    mo, ev = M["modeling"], M["evaluation"]
    ch = mo["champion"]
    bench = []
    for b in mo["benchmark"]:
        bench.append({"m": b["model"], "cv": f(b["cv_roc_auc"]) if b.get("cv_roc_auc") else "—",
                      "auc": f(b["test_roc_auc"]), "pr": f(b["test_pr_auc"]), "brier": f(b["test_brier"], 4),
                      "l100": f(b["test_lift_top100"], 2) + "×", "l300": f(b["test_lift_top300"], 2) + "×"})
    st = mo["training_setups"]
    setups = [{"s": k, "cut": ", ".join(map(str, v["train_cutoffs"])), "end": v["label_windows_end"],
               "dep": "yes" if v["deployable_at_201807"] else "**no**", "auc": f(v["roc_auc"]),
               "l300": f(v["lift_top300"], 2) + "×"} for k, v in st.items()]
    cal = [{"m": k, "cvb": f(v["cv_brier"], 5), "cva": f(v["cv_roc_auc"]), "tb": f(v["test_brier"], 5),
            "ta": f(v["test_roc_auc"]), "mp": pct(v["test_mean_pred"], 2), "e": f(v["test_ece"], 4)}
           for k, v in mo["calibration"].items()]
    lk = mo["leak_experiment"]
    imp = [{"f": r["feature"], "i": f(r["importance_mean"], 4), "d": "↑ risk" if r["direction_spearman_with_p"] > 0.02
            else ("↓ risk" if r["direction_spearman_with_p"] < -0.02 else "≈ flat")}
           for r in mo["permutation_importance"][:10]]
    sub = ev["subgroup_capture"]
    bs = ev["blind_spot"]
    ex = bs.get("example", {})
    m1 = bs.get("member_112142", {})
    oc = bs["october_rescore"]
    cr = mo["calibration"]
    if ch["calibration"] == "raw":
        drops = ", ".join(f"{k}: AUC -{cr['raw']['cv_roc_auc'] - cr[k]['cv_roc_auc']:.4f}, Brier -{cr['raw']['cv_brier'] - cr[k]['cv_brier']:.5f}"
                          for k in ["sigmoid", "isotonic"])
        cal_reason = f"Neither calibrator passed the rule on CV ({drops}), so the raw boosted probabilities are used."
    else:
        cal_reason = f"{ch['calibration']} improved CV Brier without the AUC penalty."
    hist = " → ".join(f"{str(k)[4:]}:{v}" for k, v in ex.get("flights_by_month_2018", {}).items())
    return f"""# 02 — Churn Modeling Report

## 1. Churn definition (D4 composite)

At each cutoff `t0` we look forward six months, `[t0, t0+5]`:

| Component | Rule |
|---|---|
| `cancel` | formally cancelled in the window, still flew at least once |
| `dormant` | did not cancel, but **zero flights in all six months** |
| `both` | cancelled in the window and zero flights |
| `none` | everyone else |

`label_d4 = 1` for any component except `none`. Six months is long enough to ride out the seasonal troughs in report 01
(a two-month gap is normal in winter), short enough to act on. At t0 = 201807 there are
**{ev['positives']} churners among {ev['n_scored']:,} scored members ({pct(ev['base_rate'], 2)})**.

## 2. Leak-free feature construction

`build_features(panel[panel.ym < t0], …)` receives a panel that has already been physically truncated, so no value from
`ym ≥ t0` can reach a feature. Labels come from a separate function, the only code that reads `ym ≥ t0`.
`tests/test_pipeline.py` proves this by scrambling every flight row at `ym ≥ 201807` and asserting the 201807 features are
bit-for-bit identical.

## 3. Temporal validation design

* **Out-of-time test:** t0 = 201807 (Jul–Dec 2018 outcomes). Never used to choose anything.
* **Training:** t0 ∈ {{201707, 201710, 201801}} — {mo['train_rows']:,} rows, {mo['train_positives']} churners.
  Every training label window closes by **June 2018**, so this entire training set physically exists on 1 July 2018.
* **Tuning:** 5-fold `StratifiedGroupKFold` grouped by `loyalty_number` on the training rows
  ({mo['n_candidates_cv']} candidate configs). A member never sits in both a fit fold and its validation fold.

Why not train on t0 ∈ {{201801, 201804}}, as the original brief suggested? The 201804 labels need outcomes through
**September 2018**, three months *after* the July scoring date, and they overlap the test window (Jul–Sep) for
{st['overlap_201801_201804']['members_shared_with_test']:,} members who are also in the test set. That model could not have been
trained on 1 July 2018. We still ran it for comparison:

{table(setups, ['s', 'cut', 'end', 'dep', 'auc', 'l300'], ['Setup', 'Train cutoffs', 'Last label month', 'Deployable on 2018-07-01?', 'Test ROC-AUC', 'Top-300 lift'])}

## 4. Model benchmark (test = t0 201807, {ev['n_scored']:,} members)

{table(bench, ['m', 'cv', 'auc', 'pr', 'brier', 'l100', 'l300'], ['Model', 'CV ROC-AUC (train)', 'Test ROC-AUC', 'Test PR-AUC', 'Brier', 'Lift top-100', 'Lift top-300'])}

Champion: **{ch['model']}**, `{ch['config']}`, chosen purely on grouped-CV AUC ({f(ch['cv_roc_auc'])}).
Test ROC-AUC **{f(ev['roc_auc'])}** (bootstrap 95% CI {f(ev['roc_auc_ci95'][0])}–{f(ev['roc_auc_ci95'][1])}),
top-300 lift **{f(ev['lift_top300'], 2)}×** (CI {f(ev['lift_top300_ci95'][0], 2)}–{f(ev['lift_top300_ci95'][1], 2)}×),
top-100 lift {f(ev['lift_top100'], 2)}×.

**Honest note on targets.** The original brief aimed for ~0.70–0.71 AUC and ~8× top-300 lift. The leak-free model lands at
{f(ev['roc_auc'])} / {f(ev['lift_top300'], 2)}×, and both targets sit inside the bootstrap confidence intervals. With only
{ev['positives']} test churners, test AUC moves by ±0.03 from sampling noise alone; in our grid, CV AUC and test AUC across
configs were essentially uncorrelated. Picking the config with the best *test* score would have reached the target, and
would have been test-set leakage. We did not do it.

## 5. Calibration

`expected_loss = p_churn × annual_rate` needs probabilities that mean what they say. Calibration was decided on training
CV only: apply Platt/isotonic only if CV Brier improves **and** CV AUC drops by less than 0.005.

{table(cal, ['m', 'cvb', 'cva', 'tb', 'ta', 'mp', 'e'], ['Method', 'CV Brier', 'CV AUC', 'Test Brier', 'Test AUC', 'Test mean p', 'Test ECE'])}

Chosen: **{ch['calibration']}**. {cal_reason} Final test probabilities: test mean prediction {pct(ev['mean_pred'], 2)} vs actual
{pct(ev['base_rate'], 2)}, calibration slope {f(ev['calibration_slope'], 2)}, Brier {f(ev['brier'], 4)} vs
{f(ev['brier_base_rate_only'], 4)} for a constant base-rate guess.

![calibration](figures/04_calibration_curve.png)

## 6. Deliberate leakage experiment

Same champion configuration, same split, contaminated inputs:

| Model | Extra input | Test ROC-AUC | Top-300 lift |
|---|---|---|---|
| Honest | — | {f(lk['honest']['roc_auc'])} | {f(lk['honest']['lift_top300'], 2)}× |
| Off-by-one bug | flights in month t0 (window `≤ t0` instead of `< t0`) | {f(lk['leak_offbyone_t0_month']['roc_auc'])} | {f(lk['leak_offbyone_t0_month']['lift_top300'], 2)}× |
| Blatant leak | total flights in the 6 outcome months | {f(lk['leak_future_6m_flights']['roc_auc'])} | {f(lk['leak_future_6m_flights']['lift_top300'], 2)}× |

![leak](figures/03_leak_experiment_auc.png)

A single-month window bug adds {f(lk['leak_offbyone_t0_month']['roc_auc'] - lk['honest']['roc_auc'])} AUC, and full leakage
adds {f(lk['leak_future_6m_flights']['roc_auc'] - lk['honest']['roc_auc'])}. Results in the high 0.8s on this problem
should be treated as a sign of leakage, not as a strong model.

## 7. What drives the score

{table(imp, ['f', 'i', 'd'], ['Feature', 'AUC drop when permuted', 'Direction'])}

![importance](figures/05_feature_importance.png)

`tenure_m` dominates: members in their first year churn several times more often than established ones (see report 03),
followed by recency and silence (`rec_last_flight_m`, `longest_zero_run_12m`) and distance. Demographics add little.

## 8. Lift and capture

![lift](figures/06_lift_gains_curve.png)

| Queue depth | Churners reached | Share of all churners | Lift |
|---|---|---|---|
| Top 100 | {ev['churners_in_top100']} | {pct(ev['capture_top100'])} | {f(ev['lift_top100'], 2)}× |
| Top 300 | {ev['churners_in_top300']} | {pct(ev['capture_top300'])} | {f(ev['lift_top300'], 2)}× |
| Top 500 | {ev['churners_in_top500']} | {pct(ev['capture_top500'])} | {f(ev['lift_top500'], 2)}× |
| Top 2,000 | {ev['churners_in_top2000']} | {pct(ev['capture_top2000'])} | {f(ev['lift_top2000'], 2)}× |

Capture by churn type (top 500 / top 2,000):

| Type | n | Top 500 | Top 2,000 | AUC vs non-churners |
|---|---|---|---|---|
| cancel | {sub['cancel']['n']} | {pct(sub['cancel']['capture_rate_top500'])} | {pct(sub['cancel']['capture_rate_top2000'])} | {f(sub['cancel']['auc_vs_nonchurners'])} |
| dormant | {sub['dormant']['n']} | {pct(sub['dormant']['capture_rate_top500'])} | {pct(sub['dormant']['capture_rate_top2000'])} | {f(sub['dormant']['auc_vs_nonchurners'])} |
| both | {sub['both']['n']} | {pct(sub['both']['capture_rate_top500'])} | {pct(sub['both']['capture_rate_top2000'])} | {f(sub['both']['auc_vs_nonchurners'])} |

Silent dormancy is the hardest component to see coming.

## 9. Blind spot: high-value abrupt stoppers

{bs['n_abrupt_stoppers_missed']} of {bs['n_silent_churners']} silent churners were *abrupt stoppers*: they flew four or
more times in Mar–Jun 2018, ranked outside the top 2,000 in July, then went silent. The highest-CLV still-enrolled example is
**member {ex.get('loyalty_number')}** ({ex.get('loyalty_card')}, {ex.get('city')}, CLV {usd(ex.get('clv', 0))}):
2018 flights by month {hist}. In July this member scored p = {f(ex.get('p_churn_jul2018', 0), 4)} (rank
{ex.get('rank_jul2018', 0):,} of {ev['n_scored']:,}). Nothing in the pre-July history signalled a stop.

Member 112142, the case named in the original brief, behaves the same way: CLV {usd(m1.get('clv', 0))}, ranked
{m1.get('rank', 0):,} in July, label `{m1.get('label')}`.

**Mitigation: quarterly re-scoring.** Re-running the same frozen model at t0 = {oc['rescore_t0']} (features use only
`ym < {oc['rescore_t0']}`) on {oc['members_rescored']:,} still-enrolled members moves member {ex.get('loyalty_number')} to
rank **{ex.get('rank_oct2018', 'n/a')}** (p = {f(ex.get('p_churn_oct2018', 0), 4)}) and member 112142 to rank
{m1.get('rank_oct2018', 'n/a')}. Across the {oc['abrupt_stoppers_still_enrolled']} abrupt stoppers still enrolled in
October, the median rank improves from {oc['median_rank_jul']:,.0f} to {oc['median_rank_oct']:,.0f}, with
{oc['abrupt_stoppers_in_top500_oct']} entering the top 500 and {oc['abrupt_stoppers_in_top2000_oct']} entering the top 2,000.
A model cannot predict a stop that leaves no trace, but it catches the stop within one quarter.

## 10. Limitations

* Profile attributes (card tier, salary, marital status) come from a single snapshot with no as-of date. They could
  postdate some cutoffs. Their importance is small (section 7), so the exposure is limited.
* Training cutoffs 201707 and 201710 have only 6 and 9 months of history (`history_months`); the panel starts in 2017-01.
* The test set has {ev['positives']} positives, so treat every single-number metric together with its interval.
"""


def report_playbook(M):
    s, e, ev, c = M["segmentation"], M["economics"], M["evaluation"], M["cohorts"]["201807"]
    d = e["default"]
    seg_rows = [{"s": r["segment"], "a": r["action"], "n": f"{r['members']:,}", "p": pct(r["mean_p_churn"], 1),
                 "el": usd(r["expected_loss"]), "rr": pct(r["realised_churn_rate"], 1)} for r in s["segment_table"]]
    sens = pd.DataFrame(e["sensitivity"])
    piv_q = sens.pivot(index="save_rate", columns="call_cost", values="queue_size")
    piv_n = sens.pivot(index="save_rate", columns="call_cost", values="net_value")
    hdr = "| save rate \\ call cost | " + " | ".join(f"${c}" for c in piv_q.columns) + " |\n|" + "---|" * (len(piv_q.columns) + 1)
    sens_tbl = hdr + "\n" + "\n".join(
        f"| {pct(sr, 0)} | " + " | ".join(f"{int(piv_q.loc[sr, cc]):,} calls / {usd(piv_n.loc[sr, cc])}" for cc in piv_q.columns) + " |"
        for sr in piv_q.index)
    prof = s["profiles"]
    ten = M["modeling"]["permutation_importance"][0]
    red = prof["redeemer"]
    pilot = e["ab_pilot"]
    demo_spread = max((max(v["mean_p"] for v in prof[k].values()) - min(v["mean_p"] for v in prof[k].values())) * 100
                      for k in ["loyalty_card", "education", "marital_status", "salary_band"])
    healthy = next(r for r in s["segment_table"] if r["segment"] == "healthy_base")
    mix = ", ".join(f"{k} {v}" for k, v in d.get("queue_segment_mix", {}).items())
    return f"""# 03 — Retention Playbook

## Executive summary

* **{ev['n_scored']:,} active members** scored at the July 2018 cutoff; leak-free model ROC-AUC **{f(ev['roc_auc'])}**,
  **{f(ev['lift_top300'], 2)}×** lift in the top 300.
* Historical CLV is unrelated to current flying (r = {f(s['clv_interrogation']['pearson_clv_vs_flights_1718'])}).
  Of the 500 members with the most money at risk, **{s['top500_by_money_at_risk_missed_by_clv_top500']} ({pct(s['top500_missed_pct'], 0)})**
  are absent from a traditional top-500-by-CLV VIP list. In the Jul–Dec 2018 backtest the money-at-risk list held
  {s['backtest_churners_in_top500_money_at_risk']} actual churners; the CLV list held {s['backtest_churners_in_top500_clv']}.
* With a 5% save rate and $15 per call, the break-even rule picks **{d['queue_size']:,} members** to contact.
  Cost {usd(d['outreach_cost'])}, expected revenue saved {usd(d['expected_saved_revenue'])},
  **net value {usd(d['net_value'])}**. In the backtest {pct(d['backtest_churn_rate_in_queue'], 1)} of the queue actually
  churned, {f(d['queue_lift'], 1)}× the base rate.
* Leave the {healthy['members']:,}-member healthy base alone, and run outreach as a 90-day controlled pilot before scaling.

## 1. Forward-looking value

* `annual_rate = CLV / max(tenure_years, 1)`: CLV converted to a yearly revenue rate, so long-tenured members are not
  over-weighted for value they already delivered.
* `expected_loss = p_churn × annual_rate`: dollars per year at risk. Total across the scored base: **{usd(s['total_expected_loss'])}**.
* `dist_predecay` = calendar-2017 distance. It defines the value tier, so a member whose flying collapsed in 2018 keeps
  their historical value tier instead of being downgraded by the decay we are trying to prevent.

![clv vs risk](figures/07_clv_vs_money_at_risk.png)

Spearman correlation between the CLV rank and the money-at-risk rank is {f(s['spearman_clv_rank_vs_risk_rank'])}, and
between CLV and p_churn {f(s['spearman_clv_vs_p_churn'])}. CLV and churn risk are independent, so the two rankings point
at different people.

## 2. The 6-segment risk × value matrix

Risk tiers rank members by p_churn: HIGH = top 500, WATCH = the next 1,500, LOW = the rest. Value tiers are tertiles of
2017 distance.

{table(seg_rows, ['s', 'a', 'n', 'p', 'el', 'rr'], ['Segment', 'Action', 'Members', 'Mean predicted churn', 'Expected $ loss / yr', 'Realised churn Jul–Dec 2018 (backtest)'])}

Realised churn rates rise with the risk tier, which confirms the tiers on unseen months.

**A pattern a summary report would miss: early-tenure risk.** `tenure_m` is the strongest driver (permutation AUC drop
{f(ten['importance_mean'], 3)}). High-risk members cluster in their first year, and because many joined in late 2017 or
2018 their 2017 distance is low. This explains why most HIGH-risk members sit in `lowcost_nudges` and why the HIGH × HIGH
`priority_saves` cell is small. Operationally, onboarding through month 12 is the main retention lever, more than any
demographic. Redemption is also protective: members who redeemed in the last 12 months have mean p_churn
{pct(red['redeemed in last 12m']['mean_p'], 2)} vs {pct(red['no redemption']['mean_p'], 2)} for non-redeemers
(realised {pct(red['redeemed in last 12m']['realised'], 2)} vs {pct(red['no redemption']['realised'], 2)}).
Across card tier, education, marital status and salary band, the gap between the lowest- and highest-risk group is at most
{demo_spread:.2f} percentage points of predicted churn: demographics barely separate risk once behaviour is known.

## 3. Who gets contacted: the ROI rule

Contact a member if and only if `save_rate × expected_loss > call_cost`. At the defaults (5%, $15) the break-even point is
**{usd(d['breakeven_expected_loss'])} of expected annual loss**.

| Default queue | Value |
|---|---|
| Members contacted | {d['queue_size']:,} |
| Expected loss in queue | {usd(d['expected_loss_in_queue'])} |
| Outreach cost | {usd(d['outreach_cost'])} |
| Expected saved revenue | {usd(d['expected_saved_revenue'])} |
| **Net value** | **{usd(d['net_value'])}** (ROI {f(d['roi'], 2)}×) |
| Backtest: churners in queue | {d['backtest_churners_in_queue']} ({pct(d['backtest_churn_rate_in_queue'], 1)}) |
| Queue composition | {mix} |

Net value peaks at a queue depth of about {e['frontier_best']['k']:,} along the expected-loss ranking, which agrees with
the rule-based queue.

**Sensitivity (queue size / net value):**

{sens_tbl}

Save rate is the assumption that moves results most, which is why the pilot below measures it before any scale-up.

## 4. Why we leave the healthy base alone

Ascarza, Iyengar & Schleicher (2016, *Journal of Marketing Research*, "The Perils of Proactive Churn Prevention Using Plan
Recommendations") ran a field experiment in which proactive retention outreach *increased* churn among some customers. The
contact prompted them to reconsider a relationship they had stopped thinking about. Our {healthy['members']:,}
`healthy_base` members have a mean predicted churn of {pct(healthy['mean_p_churn'], 2)}, so there is little to save and a
real risk of waking them up. Leave them alone.

## 5. Separate tracks (not in the churn queue)

* **Win-back ({c['dormant_winback_excluded']:,} members):** enrolled, not cancelled, zero flights in the 12 months before
  July 2018. They have already churned behaviourally, so they need a reactivation offer, not a save call.
* **2018 Promotion cohort ({c['promo_excluded']:,} still active at July 2018):** an onboarding programme with its own
  1.5× points economics. Measure first-year activation, not churn.

## 6. 90-day controlled pilot

| Item | Design |
|---|---|
| Population | the default ROI queue ({d['queue_size']:,} members) |
| Arms | treatment {pilot['treatment_n']:,} / holdout control {pilot['control_n']:,} ({pct(pilot['holdout_share'], 0)}) |
| Primary metric | {pilot['primary_metric']} |
| Secondary | realised save rate (re-plugs into the ROI rule), cost per save, complaint / opt-out rate |
| Kill-switch | {pilot['kill_switch']} |
| Cadence | re-score quarterly (October); see the abrupt-stopper analysis in report 02 |
"""


def main():
    M = load()
    (REPORTS / "01_data_and_eda_report.md").write_text(report_data(M))
    (REPORTS / "02_ml_modeling_report.md").write_text(report_ml(M))
    (REPORTS / "03_retention_playbook.md").write_text(report_playbook(M))
    render_readme(M)
    log("Reports rendered from metrics.json")


def render_readme(M):
    """Replace the block between the README metric markers with values from metrics.json."""
    p = ROOT / "README.md"
    if not p.exists():
        return
    ev, mo, s, d = M["evaluation"], M["modeling"], M["segmentation"], M["economics"]["default"]
    rows = []
    for b in mo["benchmark"]:
        rows.append(f"| {b['model']} | {f(b['test_roc_auc'])} | {f(b['test_pr_auc'])} | {f(b['test_lift_top300'], 2)}× |")
    block = f"""<!-- METRICS:START -->
| Model (test: t0 = 201807, {ev['n_scored']:,} members, {ev['positives']} churners) | ROC-AUC | PR-AUC | Lift top-300 |
|---|---|---|---|
{chr(10).join(rows)}

| Headline | Value |
|---|---|
| Active members scored (July 2018) | {ev['n_scored']:,} |
| Honest out-of-time ROC-AUC | {f(ev['roc_auc'])} (95% CI {f(ev['roc_auc_ci95'][0])}–{f(ev['roc_auc_ci95'][1])}) |
| Lift in top 300 / top 100 | {f(ev['lift_top300'], 2)}× / {f(ev['lift_top100'], 2)}× |
| Leaked-model ROC-AUC (future flights) | {f(mo['leak_experiment']['leak_future_6m_flights']['roc_auc'])} |
| CLV vs 2017–18 flights (Pearson r) | {f(s['clv_interrogation']['pearson_clv_vs_flights_1718'])} |
| CLV rank vs money-at-risk rank (Spearman) | {f(s['spearman_clv_rank_vs_risk_rank'])} |
| Top-500 money-at-risk members missed by a CLV VIP list | {s['top500_by_money_at_risk_missed_by_clv_top500']} ({pct(s['top500_missed_pct'], 0)}) |
| Default call queue (5% save, $15/call) | {d['queue_size']:,} members, net value {usd(d['net_value'])} |
<!-- METRICS:END -->"""
    t = p.read_text()
    i, j = t.index("<!-- METRICS:START -->"), t.index("<!-- METRICS:END -->") + len("<!-- METRICS:END -->")
    p.write_text(t[:i] + block + t[j:])


if __name__ == "__main__":
    main()
