# 01 — Data Quality & Exploratory Analysis

*All figures in this report are rendered from `models/metrics.json` by `src/reports.py`.*

## 1. Inputs

| Table | Rows | Grain |
|---|---|---|
| Customer Loyalty History | 16,737 | one row per member (16,737 unique) |
| Customer Flight Activity | 392,936 | member × month, 2017-01 → 2018-12 (with duplicates) |
| Calendar | 2,557 | day, 2012-01-01 → 2018-12-31 |

## 2. Five data-quality traps and how each was handled

**1. Duplicate member-month rows — aggregate, never drop.**
3,871 surplus rows sit on 3,847 duplicated (Loyalty Number, Year, Month) keys
(7,718 rows in total; only 1,922 are exact copies).
839 keys carry two or more rows with non-zero flights, so they are
partial records of the same month, not copies. `drop_duplicates()` would silently delete
1,648 flights. We `groupby(...).sum()` instead, giving a clean panel of
**389,065 rows × 12 columns** covering 16,737 members,
201701–201812, with 0 nulls.

**2. Salary nulls are structural.** 4,238 salaries are missing and 100% of
them belong to `Education == College` (there are 4,238 College members, so *every* College member lacks a salary).
This is a collection rule, not random missingness. NaN is preserved in the clean table; tree models consume NaN natively and
the logistic baseline uses `SimpleImputer(add_indicator=True)` inside its pipeline.

**3. Negative salaries.** 20 rows have negative salary. We do not guess whether the sign is a typo,
so they are set to NaN and flagged (`salary_negative_flag`).

**4. Temporal validity.** The panel carries `ym`, `pre_enrollment`, `post_cancellation` and `season`.
0 flights occur after a cancellation (the data is internally consistent there);
8,251 flights are recorded *before* the member's enrollment month — a quirk we keep (it is real
pre-cutoff history) but flag.

**5. The 2018 Promotion cohort is a different population.** 971 members enrolled via the 2018 promotion
(201802–201804), with a median of
10 months of post-enrollment history and a median points-per-km of
1.50 vs 1.00 for the
15,766 Standard members. They are scored on a separate onboarding track, not mixed into churn training.

## 3. Seasonality

![seasonality](figures/01_seasonality_flights.png)

Flights swing strongly by month, so "no flights for two months" means very different things in February and July.
This is why the churn label requires **six** consecutive zero-flight months rather than a short gap.

## 4. Scored population at each cutoff

| t0 | enrolled & not cancelled | 2018 promo excluded | win-back excluded (0 flights in 12m) | scored | churners | base rate | churn mix |
|---|---|---|---|---|---|---|---|
| 201707 | 11,338 | 0 | 621 | 10,717 | 305 | 2.85% | cancel 223, dormant 54, both 28 |
| 201710 | 11,837 | 0 | 610 | 11,227 | 352 | 3.14% | cancel 238, dormant 84, both 30 |
| 201801 | 12,305 | 0 | 589 | 11,716 | 360 | 3.07% | cancel 238, dormant 88, both 34 |
| 201804 | 12,972 | 624 | 314 | 12,034 | 353 | 2.93% | cancel 260, dormant 68, both 25 |
| 201807 | 13,699 | 965 | 564 | 12,170 | 319 | 2.62% | cancel 209, dormant 81, both 29 |

## 5. Interrogating historical CLV

![clv](figures/02_clv_vs_activity.png)

Across all 16,737 members, CLV is uncorrelated with what members actually did in 2017–2018:

| Activity measure (2017–2018) | Pearson r | p-value | Spearman ρ |
|---|---|---|---|
| Flights | -0.005 | 0.49 | 0.009 |
| Distance | -0.004 | 0.59 | 0.009 |
| Points earned | -0.002 | 0.76 | 0.009 |

CLV follows card tier, not flying:

| Card | Median CLV | Mean flights 2017–18 |
|---|---|---|
| Aurora | $8,140 | 30.6 |
| Nova | $5,799 | 30.5 |
| Star | $4,787 | 30.3 |

**Takeaway:** a VIP list sorted by CLV is a list sorted by card tier and history. It contains no information about who is
still engaged. Forward value has to be rebuilt from behaviour (see report 03).
