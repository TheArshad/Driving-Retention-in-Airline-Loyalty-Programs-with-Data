# Driving Retention in Airline Loyalty Programs with Data

Predict which active members of a Canadian airline's loyalty programme will disengage in the next six months, put a dollar
value on that risk, and turn the scores into a call queue that pays for itself, without using any information from after
the prediction date.

**Stack:** Python · pandas · scikit-learn (HistGradientBoosting) · matplotlib · Streamlit/Altair · pytest

## Verified results

All numbers below are written into this file by `src/reports.py` from `models/metrics.json` on every pipeline run.

<!-- METRICS:START -->
| Model (test: t0 = 201807, 12,170 members, 319 churners) | ROC-AUC | PR-AUC | Lift top-300 |
|---|---|---|---|
| HistGradientBoosting | 0.682 | 0.117 | 6.99× |
| GradientBoostingClassifier | 0.678 | 0.121 | 7.38× |
| Random Forest | 0.676 | 0.122 | 6.49× |
| Logistic Regression | 0.668 | 0.102 | 5.85× |
| Tuned Gradient Boosting (HistGradientBoosting) | 0.682 | 0.117 | 6.99× |
| LEAKED GB (leak_offbyone_t0_month) | 0.739 | 0.148 | 7.50× |
| LEAKED GB (leak_future_6m_flights) | 0.873 | 0.547 | 20.86× |

| Headline | Value |
|---|---|
| Active members scored (July 2018) | 12,170 |
| Honest out-of-time ROC-AUC | 0.682 (95% CI 0.648–0.719) |
| Lift in top 300 / top 100 | 6.99× / 8.39× |
| Leaked-model ROC-AUC (future flights) | 0.873 |
| CLV vs 2017–18 flights (Pearson r) | -0.005 |
| CLV rank vs money-at-risk rank (Spearman) | 0.543 |
| Top-500 money-at-risk members missed by a CLV VIP list | 425 (85%) |
| Default call queue (5% save, $15/call) | 762 members, net value $24,347 |
<!-- METRICS:END -->

## What makes this project rigorous

1. **Churn = cancellation *or* silence.** A member counts as churned if they cancel in `[t0, t0+5]` *or* book zero flights
   for six straight months. Six months rides out the strong seasonality (`reports/figures/01_seasonality_flights.png`).
2. **Zero leakage by construction.** `build_features()` only ever receives `panel[panel.ym < t0]` and asserts it. A pytest
   scrambles every post-July-2018 flight record and checks that the July features stay bit-for-bit identical.
3. **Training data must exist on the scoring date.** The model trains on cutoffs 201707/201710/201801, whose outcome
   windows all close by June 2018. The brief's alternative (201801 + 201804) needs outcomes through September 2018, which
   would not exist on 1 July 2018. It is reported as a comparison, not used.
4. **Selection never touches the test set.** Hyperparameters and calibration are chosen by member-grouped 5-fold CV. The
   test set is scored once.
5. **Leakage, quantified.** The same model with an off-by-one window or future flights shows how inflated a leaky score looks.
6. **Honest about the gap.** The brief targeted ~0.70 AUC and ~8× top-300 lift. The leak-free model is slightly below both,
   with both targets inside its bootstrap CI (319 test churners). Choosing the config by test score would have "hit" the
   target. See `reports/02_ml_modeling_report.md` §4.

## Repository layout

```text
├── data/raw/                  original CSVs + problem statement / data dictionary screenshots
├── data/processed/            loyalty_clean, panel (389,065 × 12), model_table, test_scores, segments_201807
├── src/
│   ├── config.py              paths, cutoffs, seeds, economic defaults
│   ├── data_prep.py           Phase 1: audit, SUM-dedup, monthly panel, validity flags
│   ├── features.py            Phase 2: leak-free rolling features + D4 labels at each cutoff
│   ├── train_ml.py            Phase 3: benchmark, grouped-CV tuning, calibration, leak experiment, importance
│   ├── evaluate.py            Phase 4: backtest, lift/gains, subgroup capture, blind-spot + October re-score, figures
│   ├── segmentation.py        Phase 5: CLV interrogation, expected_loss, 6-segment matrix
│   ├── economics.py           Phase 6: ROI rule, sensitivity grid, frontier, pilot design (+ renders reports)
│   ├── reports.py             renders reports/*.md and this README's metrics block from metrics.json
│   └── plotstyle.py           shared chart style
├── models/                    churn_gb_model.joblib, feature_list.json, metrics.json
├── app/retention_console.py   3-tab Streamlit Retention Console
├── tests/test_pipeline.py     data quality, leakage perturbation, artifacts, segments, ROI, app boot
├── reports/                   01 data & EDA · 02 ML modeling · 03 retention playbook · figures/
├── run_pipeline.py            one command: phases 1–6 + pytest
└── BUILD_LOG.md               timestamped log of every run
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py                                  # rebuild everything + run tests (~5 min)
pytest -v tests/test_pipeline.py                        # tests only
streamlit run app/retention_console.py                  # open the console at http://localhost:8501
```

## The Retention Console

* **Sidebar:** save-rate and cost-per-call sliders; the queue, KPIs and segment counts update live.
* **Action queue:** ranked members with p_churn, $/yr at stake and recommended action; CSV export; a member inspector
  with pre-July-2018 flight history and the trailing silence highlighted in red. No outcome labels appear in this tab.
* **Segment grid:** the 6-segment matrix, the rationale for leaving the healthy base alone (Ascarza et al., 2016), and
  the win-back / 2018-promotion tracks.
* **Evidence:** honest vs leaked AUC, cumulative gains with the current queue depth marked, feature importance, CLV rank
  vs money-at-risk rank, and the abrupt-stopper blind spot.

## Data

IBM / Maven Analytics Airline Loyalty Program sample: 16,737 members, monthly flight activity 2017–2018.
