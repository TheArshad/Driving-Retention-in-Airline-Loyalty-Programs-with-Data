# 02 — Churn Modeling Report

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
**319 churners among 12,170 scored members (2.62%)**.

## 2. Leak-free feature construction

`build_features(panel[panel.ym < t0], …)` receives a panel that has already been physically truncated, so no value from
`ym ≥ t0` can reach a feature. Labels come from a separate function, the only code that reads `ym ≥ t0`.
`tests/test_pipeline.py` proves this by scrambling every flight row at `ym ≥ 201807` and asserting the 201807 features are
bit-for-bit identical.

## 3. Temporal validation design

* **Out-of-time test:** t0 = 201807 (Jul–Dec 2018 outcomes). Never used to choose anything.
* **Training:** t0 ∈ {201707, 201710, 201801} — 33,660 rows, 1017 churners.
  Every training label window closes by **June 2018**, so this entire training set physically exists on 1 July 2018.
* **Tuning:** 5-fold `StratifiedGroupKFold` grouped by `loyalty_number` on the training rows
  (30 candidate configs). A member never sits in both a fit fold and its validation fold.

Why not train on t0 ∈ {201801, 201804}, as the original brief suggested? The 201804 labels need outcomes through
**September 2018**, three months *after* the July scoring date, and they overlap the test window (Jul–Sep) for
11,899 members who are also in the test set. That model could not have been
trained on 1 July 2018. We still ran it for comparison:

| Setup | Train cutoffs | Last label month | Deployable on 2018-07-01? | Test ROC-AUC | Top-300 lift |
|---|---|---|---|---|---|
| deployable_201707_201710_201801 | 201707, 201710, 201801 | 201806 | yes | 0.682 | 6.99× |
| single_201801 | 201801 | 201806 | yes | 0.656 | 6.74× |
| overlap_201801_201804 | 201801, 201804 | 201809 | **no** | 0.679 | 7.38× |

## 4. Model benchmark (test = t0 201807, 12,170 members)

| Model | CV ROC-AUC (train) | Test ROC-AUC | Test PR-AUC | Brier | Lift top-100 | Lift top-300 |
|---|---|---|---|---|---|---|
| HistGradientBoosting | 0.702 | 0.682 | 0.117 | 0.0243 | 8.39× | 6.99× |
| GradientBoostingClassifier | 0.697 | 0.678 | 0.121 | 0.0243 | 8.01× | 7.38× |
| Random Forest | 0.692 | 0.676 | 0.122 | 0.0243 | 9.54× | 6.49× |
| Logistic Regression | 0.678 | 0.668 | 0.102 | 0.0248 | 7.25× | 5.85× |
| Tuned Gradient Boosting (HistGradientBoosting) | 0.702 | 0.682 | 0.117 | 0.0243 | 8.39× | 6.99× |
| LEAKED GB (leak_offbyone_t0_month) | — | 0.739 | 0.148 | 0.0238 | 11.45× | 7.50× |
| LEAKED GB (leak_future_6m_flights) | — | 0.873 | 0.547 | 0.0157 | 38.15× | 20.86× |

Champion: **Tuned Gradient Boosting (HistGradientBoosting)**, `hgb_d3_lr0.05_leaf100_l21.0`, chosen purely on grouped-CV AUC (0.702).
Test ROC-AUC **0.682** (bootstrap 95% CI 0.648–0.719),
top-300 lift **6.99×** (CI 5.26–8.58×),
top-100 lift 8.39×.

**Honest note on targets.** The original brief aimed for ~0.70–0.71 AUC and ~8× top-300 lift. The leak-free model lands at
0.682 / 6.99×, and both targets sit inside the bootstrap confidence intervals. With only
319 test churners, test AUC moves by ±0.03 from sampling noise alone; in our grid, CV AUC and test AUC across
configs were essentially uncorrelated. Picking the config with the best *test* score would have reached the target, and
would have been test-set leakage. We did not do it.

## 5. Calibration

`expected_loss = p_churn × annual_rate` needs probabilities that mean what they say. Calibration was decided on training
CV only: apply Platt/isotonic only if CV Brier improves **and** CV AUC drops by less than 0.005.

| Method | CV Brier | CV AUC | Test Brier | Test AUC | Test mean p | Test ECE |
|---|---|---|---|---|---|---|
| raw | 0.02819 | 0.702 | 0.02432 | 0.682 | 2.44% | 0.0043 |
| sigmoid | 0.02812 | 0.695 | 0.02437 | 0.673 | 2.40% | 0.0057 |
| isotonic | 0.02809 | 0.696 | 0.02430 | 0.672 | 2.36% | 0.0049 |

Chosen: **raw**. Neither calibrator passed the rule on CV (sigmoid: AUC -0.0070, Brier -0.00007, isotonic: AUC -0.0059, Brier -0.00010), so the raw boosted probabilities are used. Final test probabilities: test mean prediction 2.44% vs actual
2.62%, calibration slope 0.91, Brier 0.0243 vs
0.0255 for a constant base-rate guess.

![calibration](figures/04_calibration_curve.png)

## 6. Deliberate leakage experiment

Same champion configuration, same split, contaminated inputs:

| Model | Extra input | Test ROC-AUC | Top-300 lift |
|---|---|---|---|
| Honest | — | 0.682 | 6.99× |
| Off-by-one bug | flights in month t0 (window `≤ t0` instead of `< t0`) | 0.739 | 7.50× |
| Blatant leak | total flights in the 6 outcome months | 0.873 | 20.86× |

![leak](figures/03_leak_experiment_auc.png)

A single-month window bug adds 0.057 AUC, and full leakage
adds 0.192. Results in the high 0.8s on this problem
should be treated as a sign of leakage, not as a strong model.

## 7. What drives the score

| Feature | AUC drop when permuted | Direction |
|---|---|---|
| tenure_m | 0.1445 | ↓ risk |
| rec_last_flight_m | 0.0147 | ↑ risk |
| longest_zero_run_12m | 0.0075 | ↑ risk |
| card_nova | 0.0046 | ↑ risk |
| dist_12m | 0.0045 | ↓ risk |
| red_ratio_12m | 0.0036 | ↓ risk |
| fl_3m | 0.0024 | ↓ risk |
| fl_6m | 0.0014 | ≈ flat |
| prov_bc | 0.0013 | ↓ risk |
| active_m_12m | 0.0009 | ↓ risk |

![importance](figures/05_feature_importance.png)

`tenure_m` dominates: members in their first year churn several times more often than established ones (see report 03),
followed by recency and silence (`rec_last_flight_m`, `longest_zero_run_12m`) and distance. Demographics add little.

## 8. Lift and capture

![lift](figures/06_lift_gains_curve.png)

| Queue depth | Churners reached | Share of all churners | Lift |
|---|---|---|---|
| Top 100 | 22 | 6.9% | 8.39× |
| Top 300 | 55 | 17.2% | 6.99× |
| Top 500 | 79 | 24.8% | 6.03× |
| Top 2,000 | 145 | 45.5% | 2.77× |

Capture by churn type (top 500 / top 2,000):

| Type | n | Top 500 | Top 2,000 | AUC vs non-churners |
|---|---|---|---|---|
| cancel | 209 | 23.4% | 43.5% | 0.681 |
| dormant | 81 | 21.0% | 40.7% | 0.635 |
| both | 29 | 44.8% | 72.4% | 0.817 |

Silent dormancy is the hardest component to see coming.

## 9. Blind spot: high-value abrupt stoppers

39 of 110 silent churners were *abrupt stoppers*: they flew four or
more times in Mar–Jun 2018, ranked outside the top 2,000 in July, then went silent. The highest-CLV still-enrolled example is
**member 131253** (Aurora, Sudbury, CLV $19,328):
2018 flights by month 01:3 → 02:0 → 03:0 → 04:3 → 05:5 → 06:0 → 07:0 → 08:0 → 09:0 → 10:0 → 11:0 → 12:0. In July this member scored p = 0.0111 (rank
9,968 of 12,170). Nothing in the pre-July history signalled a stop.

Member 112142, the case named in the original brief, behaves the same way: CLV $16,273, ranked
7,938 in July, label `dormant`.

**Mitigation: quarterly re-scoring.** Re-running the same frozen model at t0 = 201810 (features use only
`ym < 201810`) on 12,009 still-enrolled members moves member 131253 to
rank **230** (p = 0.0690) and member 112142 to rank
4355. Across the 32 abrupt stoppers still enrolled in
October, the median rank improves from 7,278 to 2,152, with
8 entering the top 500 and 15 entering the top 2,000.
A model cannot predict a stop that leaves no trace, but it catches the stop within one quarter.

## 10. Limitations

* Profile attributes (card tier, salary, marital status) come from a single snapshot with no as-of date. They could
  postdate some cutoffs. Their importance is small (section 7), so the exposure is limited.
* Training cutoffs 201707 and 201710 have only 6 and 9 months of history (`history_months`); the panel starts in 2017-01.
* The test set has 319 positives, so treat every single-number metric together with its interval.
