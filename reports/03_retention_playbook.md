# 03 — Retention Playbook

## Executive summary

* **12,170 active members** scored at the July 2018 cutoff; leak-free model ROC-AUC **0.682**,
  **6.99×** lift in the top 300.
* Historical CLV is unrelated to current flying (r = -0.005).
  Of the 500 members with the most money at risk, **425 (85%)**
  are absent from a traditional top-500-by-CLV VIP list. In the Jul–Dec 2018 backtest the money-at-risk list held
  83 actual churners; the CLV list held 15.
* With a 5% save rate and $15 per call, the break-even rule picks **762 members** to contact.
  Cost $11,430, expected revenue saved $35,777,
  **net value $24,347**. In the backtest 13.5% of the queue actually
  churned, 5.2× the base rate.
* Leave the 10,170-member healthy base alone, and run outreach as a 90-day controlled pilot before scaling.

## 1. Forward-looking value

* `annual_rate = CLV / max(tenure_years, 1)`: CLV converted to a yearly revenue rate, so long-tenured members are not
  over-weighted for value they already delivered.
* `expected_loss = p_churn × annual_rate`: dollars per year at risk. Total across the scored base: **$1,287,231**.
* `dist_predecay` = calendar-2017 distance. It defines the value tier, so a member whose flying collapsed in 2018 keeps
  their historical value tier instead of being downgraded by the decay we are trying to prevent.

![clv vs risk](figures/07_clv_vs_money_at_risk.png)

Spearman correlation between the CLV rank and the money-at-risk rank is 0.543, and
between CLV and p_churn 0.003. CLV and churn risk are independent, so the two rankings point
at different people.

## 2. The 6-segment risk × value matrix

Risk tiers rank members by p_churn: HIGH = top 500, WATCH = the next 1,500, LOW = the rest. Value tiers are tertiles of
2017 distance.

| Segment | Action | Members | Mean predicted churn | Expected $ loss / yr | Realised churn Jul–Dec 2018 (backtest) |
|---|---|---|---|---|---|
| priority_saves | Call this week | 32 | 32.7% | $12,384 | 15.6% |
| standard_saves | Send personal email | 21 | 34.8% | $15,932 | 33.3% |
| lowcost_nudges | Automated nudge | 447 | 15.4% | $508,929 | 15.0% |
| vip_watchlist | Watch monthly | 556 | 3.4% | $53,218 | 2.3% |
| watchlist | Re-check next quarter | 944 | 4.1% | $194,384 | 5.6% |
| healthy_base | Leave alone | 10,170 | 1.5% | $502,385 | 1.7% |

Realised churn rates rise with the risk tier, which confirms the tiers on unseen months.

**A pattern a summary report would miss: early-tenure risk.** `tenure_m` is the strongest driver (permutation AUC drop
0.145). High-risk members cluster in their first year, and because many joined in late 2017 or
2018 their 2017 distance is low. This explains why most HIGH-risk members sit in `lowcost_nudges` and why the HIGH × HIGH
`priority_saves` cell is small. Operationally, onboarding through month 12 is the main retention lever, more than any
demographic. Redemption is also protective: members who redeemed in the last 12 months have mean p_churn
2.23% vs 2.76% for non-redeemers
(realised 2.39% vs 2.98%).
Across card tier, education, marital status and salary band, the gap between the lowest- and highest-risk group is at most
0.77 percentage points of predicted churn: demographics barely separate risk once behaviour is known.

## 3. Who gets contacted: the ROI rule

Contact a member if and only if `save_rate × expected_loss > call_cost`. At the defaults (5%, $15) the break-even point is
**$300 of expected annual loss**.

| Default queue | Value |
|---|---|
| Members contacted | 762 |
| Expected loss in queue | $715,537 |
| Outreach cost | $11,430 |
| Expected saved revenue | $35,777 |
| **Net value** | **$24,347** (ROI 2.13×) |
| Backtest: churners in queue | 103 (13.5%) |
| Queue composition | lowcost_nudges 434, watchlist 161, healthy_base 119, vip_watchlist 22, priority_saves 14, standard_saves 12 |

Net value peaks at a queue depth of about 750 along the expected-loss ranking, which agrees with
the rule-based queue.

**Sensitivity (queue size / net value):**

| save rate \ call cost | $10 | $15 | $25 | $35 |
|---|---|---|---|---|
| 5% | 1,042 calls / $28,738 | 762 calls / $24,347 | 494 calls / $18,351 | 367 calls / $14,110 |
| 8% | 1,757 calls / $53,929 | 1,101 calls / $47,054 | 732 calls / $38,209 | 545 calls / $31,937 |
| 10% | 2,297 calls / $72,437 | 1,425 calls / $63,471 | 872 calls / $52,748 | 669 calls / $45,152 |
| 15% | 3,526 calls / $122,868 | 2,297 calls / $108,655 | 1,243 calls / $91,875 | 916 calls / $81,359 |

Save rate is the assumption that moves results most, which is why the pilot below measures it before any scale-up.

## 4. Why we leave the healthy base alone

Ascarza, Iyengar & Schleicher (2016, *Journal of Marketing Research*, "The Perils of Proactive Churn Prevention Using Plan
Recommendations") ran a field experiment in which proactive retention outreach *increased* churn among some customers. The
contact prompted them to reconsider a relationship they had stopped thinking about. Our 10,170
`healthy_base` members have a mean predicted churn of 1.49%, so there is little to save and a
real risk of waking them up. Leave them alone.

## 5. Separate tracks (not in the churn queue)

* **Win-back (564 members):** enrolled, not cancelled, zero flights in the 12 months before
  July 2018. They have already churned behaviourally, so they need a reactivation offer, not a save call.
* **2018 Promotion cohort (965 still active at July 2018):** an onboarding programme with its own
  1.5× points economics. Measure first-year activation, not churn.

## 6. 90-day controlled pilot

| Item | Design |
|---|---|
| Population | the default ROI queue (762 members) |
| Arms | treatment 686 / holdout control 76 (10%) |
| Primary metric | 6-month churn (cancel or zero flights) treatment vs control |
| Secondary | realised save rate (re-plugs into the ROI rule), cost per save, complaint / opt-out rate |
| Kill-switch | stop if treatment churn >= control churn at day 45 interim read, or cost per save > expected_loss |
| Cadence | re-score quarterly (October); see the abrupt-stopper analysis in report 02 |
