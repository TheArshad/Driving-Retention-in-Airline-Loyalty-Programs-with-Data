"""Retention Console — Streamlit app over the July 2018 scored base.

Every number is read from data/processed/ and models/metrics.json at runtime.
Tab 1 never shows outcome labels; realised outcomes appear only in Tab 3 (Evidence).
"""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.economics import queue_economics  # noqa: E402

PROC, MODELS = ROOT / "data" / "processed", ROOT / "models"
CUTOFF = 201807
BLUE, ORANGE, RED, GRAY = "#257de0", "#f47230", "#ec4647", "#9c9c9c"

st.set_page_config(page_title="Retention Console", page_icon="✈️", layout="wide")


@st.cache_data
def load():
    seg = pd.read_csv(PROC / "segments_201807.csv")
    metrics = json.loads((MODELS / "metrics.json").read_text())
    panel = pd.read_csv(PROC / "panel.csv", usecols=["loyalty_number", "ym", "flights", "distance"])
    panel = panel[panel.ym < CUTOFF]  # strictly pre-cutoff history only
    return seg, metrics, panel


seg, M, panel = load()
LABEL_COLS = ["label_d4", "label_component"]
ops = seg.drop(columns=LABEL_COLS)  # operational view: no future information

# ---------------- sidebar ----------------
st.sidebar.header("Outreach assumptions")
save_rate = st.sidebar.slider("Assumed save rate (%)", 5, 20, 5, 1) / 100
call_cost = st.sidebar.slider("Cost per call ($)", 5, 50, 15, 1)
st.sidebar.caption(
    f"Scored {len(seg):,} active members at the **July 2018** cutoff with a gradient-boosting model trained only on "
    f"cutoffs whose outcomes were known by June 2018. Features use flights strictly before {CUTOFF}. "
    f"Contact rule: save_rate × expected_loss > call_cost.")

econ = queue_economics(ops.expected_loss, save_rate, call_cost)
ops["contact"] = save_rate * ops.expected_loss > call_cost
queue = ops[ops.contact].sort_values("expected_loss", ascending=False).reset_index(drop=True)
queue.insert(0, "rank", np.arange(1, len(queue) + 1))

st.title("Loyalty Retention Console — July 2018")
k1, k2, k3 = st.columns(3)
k1.metric("Total expected revenue loss", f"${ops.expected_loss.sum():,.0f}/yr", help="Σ p_churn × annual_rate over all scored members")
k2.metric("Members worth contacting", f"{econ['queue_size']:,}", help=f"break-even expected loss = ${call_cost / save_rate:,.0f}")
k3.metric("Net value of working queue", f"${econ['net_value']:,.0f}",
          help=f"saved ${econ['expected_saved_revenue']:,.0f} − cost ${econ['outreach_cost']:,.0f}")

tab1, tab2, tab3 = st.tabs(["📞 Action queue", "🧭 Segment grid", "🔬 Evidence & model audit"])

# ---------------- Tab 1 ----------------
with tab1:
    show = queue[["rank", "loyalty_number", "city", "loyalty_card", "p_churn", "expected_loss", "segment", "action"]]
    st.dataframe(
        show, hide_index=True, width="stretch", height=420,
        column_config={
            "p_churn": st.column_config.ProgressColumn("p_churn", format="%.3f", min_value=0.0,
                                                       max_value=float(max(ops.p_churn.max(), 0.01))),
            "expected_loss": st.column_config.NumberColumn("$/yr at stake", format="dollar"),
            "loyalty_number": st.column_config.NumberColumn("loyalty_number", format="%d"),
        })
    st.download_button("⬇️ Download queue (CSV)", show.to_csv(index=False).encode(), "retention_queue_jul2018.csv", "text/csv")

    st.subheader("Member detail")
    top = queue.head(200)
    if len(top):
        pick = st.selectbox("Member (top 200 of current queue)", top.loyalty_number,
                            format_func=lambda x: f"#{int(top.loc[top.loyalty_number == x, 'rank'].iloc[0])} — {x}")
        r = top[top.loyalty_number == pick].iloc[0]
        c = st.columns(5)
        c[0].metric("Months since last flight", int(r.rec_last_flight_m))
        c[1].metric("Longest quiet spell (12m)", f"{int(r.longest_zero_run_12m)} mo")
        c[2].metric("6-month trend (flights)", f"{int(r.trend_6v6):+d}")
        c[3].metric("$/yr at stake", f"${r.expected_loss:,.0f}")
        c[4].metric("Break-even save rate", f"{call_cost / r.expected_loss:.1%}",
                    help="Minimum save rate at which calling this member pays for itself")
        h = panel[panel.loyalty_number == pick].sort_values("ym").copy()
        h["month"] = pd.to_datetime(h.ym.astype(str), format="%Y%m")
        # trailing zero-flight run before the cutoff
        trail = 0
        for v in h.flights.to_numpy()[::-1]:
            if v == 0:
                trail += 1
            else:
                break
        h["status"] = "flying"
        if trail:
            h.loc[h.index[-trail:], "status"] = "trailing silence"
        chart = alt.Chart(h).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("yearmonth(month):T", title=None),
            y=alt.Y("flights:Q", title="Flights"),
            color=alt.Color("status:N", scale=alt.Scale(domain=["flying", "trailing silence"], range=[BLUE, RED]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("yearmonth(month):T", title="Month"), "flights", "distance"])
        silent = h[h.status == "trailing silence"]
        layers = chart
        if len(silent):
            layers = alt.layer(chart, alt.Chart(silent).mark_tick(color=RED, thickness=3, size=14).encode(
                x="yearmonth(month):T", y=alt.value(0)))
        st.altair_chart(layers.properties(height=230, title=f"Flight history before July 2018 — member {pick}"),
                        width="stretch")
        st.caption("Only months before the July 2018 cutoff are shown. Red = trailing months with zero flights.")
    else:
        st.info("No member clears the break-even rule under these assumptions.")

# ---------------- Tab 2 ----------------
with tab2:
    order = ["priority_saves", "standard_saves", "lowcost_nudges", "vip_watchlist", "watchlist", "healthy_base"]
    g = ops.groupby("segment").agg(members=("loyalty_number", "size"), risk=("risk_tier", "first"),
                                   mean_p_churn=("p_churn", "mean"), dollars_at_stake=("expected_loss", "sum"),
                                   in_call_queue=("contact", "sum"), action=("action", "first")).reindex(order).reset_index()
    st.dataframe(g, hide_index=True, width="stretch", column_config={
        "mean_p_churn": st.column_config.NumberColumn(format="%.3f"),
        "dollars_at_stake": st.column_config.NumberColumn("$/yr at stake", format="dollar")})
    st.markdown("Risk tiers: HIGH = top 500 by p_churn, WATCH = next 1,500, LOW = rest. "
                "Value tiers: tertiles of calendar-2017 distance (pre-decay value).")
    hb = g[g.segment == "healthy_base"].iloc[0]
    st.info(f"**Why leave the {int(hb.members):,}-member healthy base alone?** Ascarza, Iyengar & Schleicher (2016, "
            f"*Journal of Marketing Research*) found in a field experiment that proactive retention outreach increased "
            f"churn for some customers: the contact made them reconsider. Mean predicted churn here is only "
            f"{hb.mean_p_churn:.2%}, so there is little to save and a real risk of waking members up.")
    co = M["cohorts"]["201807"]
    a, b = st.columns(2)
    a.metric("Win-back track (excluded)", f"{co['dormant_winback_excluded']:,}", help="Enrolled, zero flights in the 12 months before July 2018")
    b.metric("2018 Promotion onboarding track (excluded)", f"{co['promo_excluded']:,}", help="Separate 1.5× points programme")

# ---------------- Tab 3 ----------------
with tab3:
    st.caption("Backtest only: outcomes Jul–Dec 2018 were unknown at scoring time.")
    ev, mo = M["evaluation"], M["modeling"]
    m = st.columns(4)
    m[0].metric("Out-of-time ROC-AUC", f"{ev['roc_auc']:.3f}", help=f"95% CI {ev['roc_auc_ci95'][0]:.3f}–{ev['roc_auc_ci95'][1]:.3f}")
    m[1].metric("Lift, top 300", f"{ev['lift_top300']:.2f}×")
    m[2].metric("PR-AUC", f"{ev['pr_auc']:.3f}", help=f"base rate {ev['base_rate']:.2%}")
    m[3].metric("Mean p vs actual", f"{ev['mean_pred']:.2%} / {ev['base_rate']:.2%}")

    l, r = st.columns(2)
    lk = mo["leak_experiment"]
    names = ["Honest", "Off-by-one bug", "Future flights"]
    ld = pd.DataFrame({"model": names,
                       "roc_auc": [lk["honest"]["roc_auc"], lk["leak_offbyone_t0_month"]["roc_auc"],
                                   lk["leak_future_6m_flights"]["roc_auc"]]})
    bars = alt.Chart(ld).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("model:N", sort=names, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("roc_auc:Q", scale=alt.Scale(domain=[0, 1.0]), title="ROC-AUC (Jul–Dec 2018)"),
        color=alt.Color("model:N", scale=alt.Scale(domain=names, range=[BLUE, ORANGE, RED]), legend=None),
        tooltip=["model", alt.Tooltip("roc_auc:Q", format=".3f")])
    lbl = bars.mark_text(dy=-8).encode(text=alt.Text("roc_auc:Q", format=".3f"), color=alt.value("#191919"))
    chance = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=GRAY, strokeDash=[3, 3]).encode(y="y:Q")
    l.altair_chart(alt.layer(bars, lbl, chance).properties(title="(a) Same model: honest vs leaked inputs", height=300),
                   width="stretch")

    srt = seg.sort_values("p_churn", ascending=False)
    cum = srt.label_d4.cumsum().to_numpy() / srt.label_d4.sum()
    idx = np.unique(np.r_[np.linspace(0, len(cum) - 1, 300).astype(int)])
    gd = pd.DataFrame({"contacted": idx + 1, "pct_churners": cum[idx] * 100, "random": (idx + 1) / len(cum) * 100})
    gl = gd.melt("contacted", var_name="curve", value_name="pct")
    gl["curve"] = gl.curve.map({"pct_churners": "model", "random": "random"})
    depth = econ["queue_size"]
    base = alt.Chart(gl).mark_line(strokeWidth=2).encode(
        x=alt.X("contacted:Q", title="Members contacted (ranked by p_churn)"),
        y=alt.Y("pct:Q", title="% of churners reached"),
        color=alt.Color("curve:N", scale=alt.Scale(domain=["model", "random"], range=[BLUE, GRAY]), legend=alt.Legend(orient="top-left", title=None)),
        tooltip=["curve", "contacted", alt.Tooltip("pct:Q", format=".1f")])
    rule = alt.Chart(pd.DataFrame({"x": [depth]})).mark_rule(color=ORANGE, strokeDash=[4, 3]).encode(x="x:Q")
    lift_q = (srt.label_d4.head(depth).mean() / srt.label_d4.mean()) if depth else 0
    r.altair_chart(alt.layer(base, rule).properties(
        title=f"(b) Cumulative gains — queue depth {depth:,} → lift {lift_q:.2f}×", height=300), width="stretch")

    l2, r2 = st.columns(2)
    imp = pd.DataFrame(mo["permutation_importance"]).head(12)
    l2.altair_chart(alt.Chart(imp).mark_bar(color=BLUE, cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
        x=alt.X("importance_mean:Q", title="AUC drop when shuffled"),
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False)),
        tooltip=["feature", alt.Tooltip("importance_mean:Q", format=".4f"),
                 alt.Tooltip("direction_spearman_with_p:Q", title="direction (ρ with p)", format=".2f")]).properties(
        title="(c) Permutation feature importance", height=320), width="stretch")
    sc = seg.sample(min(3000, len(seg)), random_state=1).assign(
        group=lambda d: np.where(d.new_rank <= 500, "top 500 money at risk", "other"))
    sc = pd.concat([sc, seg[seg.new_rank <= 500].assign(group="top 500 money at risk")]).drop_duplicates("loyalty_number")
    sg = M["segmentation"]
    r2.altair_chart(alt.Chart(sc).mark_circle(size=14, opacity=0.6).encode(
        x=alt.X("clv_rank:Q", title="Old CLV VIP rank"), y=alt.Y("new_rank:Q", title="Money-at-risk rank"),
        color=alt.Color("group:N", scale=alt.Scale(domain=["other", "top 500 money at risk"], range=[GRAY, RED]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["loyalty_number", "clv", alt.Tooltip("expected_loss:Q", format="$.0f"), "clv_rank", "new_rank"]).properties(
        title=f"(d) CLV rank vs money-at-risk rank (ρ = {sg['spearman_clv_rank_vs_risk_rank']:.2f})", height=320),
        width="stretch")

    bs = ev["blind_spot"]
    ex = bs.get("example", {})
    oc = bs["october_rescore"]
    st.warning(
        f"**(e) Known blind spot: abrupt stoppers.** {bs['n_abrupt_stoppers_missed']} silent churners flew ≥4 times in "
        f"Mar–Jun 2018 yet ranked outside the top 2,000. Example: member **{ex.get('loyalty_number')}** "
        f"(CLV ${ex.get('clv', 0):,.0f}) scored p = {ex.get('p_churn_jul2018', 0):.3f} (rank {ex.get('rank_jul2018', 0):,}) in July "
        f"and then stopped flying. Re-scoring in October with the same model moves them to rank "
        f"**{ex.get('rank_oct2018', 'n/a')}**; the median rank of still-enrolled abrupt stoppers improves from "
        f"{oc['median_rank_jul']:,.0f} to {oc['median_rank_oct']:,.0f}. Re-score every quarter.")
