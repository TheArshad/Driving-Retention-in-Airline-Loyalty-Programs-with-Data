"""P3 Retention Console - Streamlit prototype (step 7).

Run from the project folder:
    streamlit run app/retention_console.py

Design system: ~/.claude/design-systems/custom/airline-loyalty-retention.md
(PostHog-warm adaptation). All data from data/clean/ artifacts (steps 1-6);
economics from playbook-report.txt parameters. The action queue never shows
the test labels (future truth); labels appear only in Evidence as backtest.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(APP)
CLEAN = os.path.join(PROJ, "data", "clean")

# design tokens (airline-loyalty-retention.md)
INK, INK_STRONG, MUTED = "#4d4f46", "#23251d", "#9ea096"
BG, SURFACE, SURFACE2, BORDER = "#fdfdf8", "#eeefe9", "#e5e7e0", "#bfc1b7"
RISK, RISK_SOFT, OK = "#B91C1C", "#F3DDDA", "#3F6C42"

ACTIONS = {
    "priority_saves": "Call this week",
    "standard_saves": "Send personal email",
    "lowcost_nudges": "Automated nudge",
    "vip_watchlist": "Watch monthly",
    "watchlist": "Re-check next quarter",
    "healthy_base": "Leave alone",
}

st.set_page_config(page_title="Retention Console", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
.kpi { border-top: 1px solid #bfc1b7; padding: 12px 4px 4px 4px; }
.kpi .num { font-size: 30px; font-weight: 700; color: #23251d; letter-spacing: -0.5px; }
.kpi .lab { font-size: 13px; font-weight: 600; color: #4d4f46;
            text-transform: uppercase; letter-spacing: 0.4px; }
.kpi .sub { font-size: 12px; color: #9ea096; }
.prov { font-size: 12px; color: #9ea096; }
h1, h2, h3 { color: #23251d; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load():
    seg = pd.read_csv(os.path.join(CLEAN, "segments_201807.csv"))
    mt = pd.read_csv(os.path.join(CLEAN, "model_table.csv"))
    mt = mt[mt["t0"] == 201807].set_index("loyalty_number")
    seg = seg.set_index("loyalty_number").join(
        mt[["longest_zero_run_12m", "fl_6m", "trend_6v6", "tenure_m"]]).reset_index()
    panel = pd.read_csv(os.path.join(CLEAN, "panel.csv"),
                        usecols=["loyalty_number", "ym", "total_flights"])
    fl = panel.pivot_table(index="loyalty_number", columns="ym",
                           values="total_flights", aggfunc="sum")
    return seg, fl


seg, flights = load()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Settings")
    save_rate = st.slider("Assumed save rate (%)", 5, 20, 5,
                          help="Share of would-be churners an outreach call keeps. "
                               "Published field experiments report 5-15%. The pilot "
                               "replaces this assumption with a measurement.") / 100
    call_cost = st.slider("Cost per call ($)", 5, 50, 15,
                          help="Sourced range for a US live-agent contact: $7-17 "
                               "(Gartner median $13.50).")
    st.markdown('<p class="prov">Scored: July 2018 - next re-score: October 2018.<br>'
                'Numbers regenerate from scripts 01-06.</p>', unsafe_allow_html=True)

# frontier economics (playbook section B logic, live). The queue IS the
# outreach-call list: every member on it cleared save_rate x p x V > call cost.
worth = save_rate * seg["expected_loss"] > call_cost
queue = seg[worth].sort_values("expected_loss", ascending=False).reset_index(drop=True)
net_value = float((save_rate * seg.loc[worth, "expected_loss"] - call_cost).sum())
total_at_risk = float(seg["expected_loss"].sum())

st.markdown("## Retention Console")
c1, c2, c3 = st.columns(3)
c1.markdown(f'<div class="kpi"><div class="num">${total_at_risk:,.0f}</div>'
            f'<div class="lab">Expected revenue loss this year if we do nothing</div>'
            f'<div class="sub">12,170 active members scored</div></div>',
            unsafe_allow_html=True)
c2.markdown(f'<div class="kpi"><div class="num">{int(worth.sum()):,}</div>'
            f'<div class="lab">Members worth contacting at these settings</div>'
            f'<div class="sub">contact pays for itself if it saves '
            f'{save_rate:.0%} of expected churn</div></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="kpi"><div class="num">${net_value:,.0f}</div>'
            f'<div class="lab">Net value of working this list</div>'
            f'<div class="sub">revenue basis; margin would be lower</div></div>',
            unsafe_allow_html=True)

tab_q, tab_g, tab_e = st.tabs(["Action queue", "Segment grid", "Evidence"])

# ---------------------------------------------------------------- queue
with tab_q:
    if queue.empty:
        st.write("No members in the selected segments at this cutoff.")
    else:
        show = queue.assign(
            rank=np.arange(1, len(queue) + 1),
            at_stake=queue["annual_rate"].map(lambda v: f"${v:,.0f}"),
            action="Call this week",
        )[["rank", "loyalty_number", "city", "loyalty_card", "p_churn",
           "at_stake", "action"]]
        st.dataframe(
            show, hide_index=True, height=420,
            column_config={
                "rank": st.column_config.NumberColumn("#", width="small"),
                "loyalty_number": st.column_config.NumberColumn("Member", format="%d"),
                "city": "City",
                "loyalty_card": "Card",
                "p_churn": st.column_config.ProgressColumn(
                    "Churn risk", min_value=0.0, max_value=1.0, format="%.2f"),
                "at_stake": "$/yr at stake",
                "action": "Do this",
            })
        st.markdown(
            '<p class="prov">This is the outreach-call list: every member on it '
            'is worth a call at the current settings. Automated nudges and '
            'watch-list monitoring run separately for their whole segments - '
            'see the Segment grid tab.</p>', unsafe_allow_html=True)
        st.download_button(
            "Export queue for ops (CSV)",
            queue.assign(rank=np.arange(1, len(queue) + 1), action="Call this week")
            [["rank", "loyalty_number", "city", "loyalty_card", "p_churn",
              "annual_rate", "segment", "action"]]
            .to_csv(index=False).encode("utf-8"),
            "retention_queue_jul2018.csv", "text/csv")

        st.markdown("### Member detail")
        pick = st.selectbox(
            "Inspect a member", queue["loyalty_number"].head(200),
            format_func=lambda m: (
                f"#{queue.index[queue['loyalty_number'] == m][0] + 1}  -  "
                f"{m}  -  {queue.set_index('loyalty_number').loc[m, 'city']}"))
        r = queue.set_index("loyalty_number").loc[pick]

        col_a, col_b = st.columns([2, 3])
        with col_a:
            st.markdown(f"**Member {pick}** - {r['city']}, {r['loyalty_card']} card")
            months_since = int(r["rec_last_flight_m"])
            run = int(r["longest_zero_run_12m"])
            f6, trend = int(r["fl_6m"]), int(r["trend_6v6"])
            st.markdown(
                f"- Last flight **{months_since} month(s)** before scoring\n"
                f"- Worst quiet spell in the past year: **{run} month(s)**\n"
                f"- Flights last 6 months: **{f6}** ({trend:+d} vs the 6 before)\n"
                f"- At stake: **\\${r['annual_rate']:,.0f}/yr** "
                f"(lifetime \\${r['clv']:,.0f})")
            st.markdown("**Call this week.**")
            be = call_cost / (r["p_churn"] * r["annual_rate"]) if r["p_churn"] > 0 else np.nan
            be_txt = "under 0.1%" if be < 0.001 else f"a {be:.1%}"
            st.markdown(
                f'<p class="prov">A ${call_cost} call on this member breaks even at '
                f'{be_txt} save rate. Published field-experiment range: 5-15%.</p>',
                unsafe_allow_html=True)
        with col_b:
            # show ONLY what was knowable at scoring time (months before Jul 2018)
            hist = flights.loc[pick].sort_index()
            hist = hist[hist.index < 201807]
            fig, ax = plt.subplots(figsize=(7, 2.2))
            x = np.arange(len(hist))
            ax.plot(x, hist.values, color=INK, linewidth=1.6)
            tail0 = 0
            for v in hist.values[::-1]:
                if v == 0:
                    tail0 += 1
                else:
                    break
            if tail0:
                ax.plot(x[-tail0:], hist.values[-tail0:], color=RISK, linewidth=2.4)
            ax.set_xticks(x[::6])
            ax.set_xticklabels([str(c) for c in hist.index[::6]], fontsize=8, color=INK)
            ax.set_ylabel("flights/mo", fontsize=8, color=INK)
            ax.spines[["top", "right"]].set_visible(False)
            for s in ["left", "bottom"]:
                ax.spines[s].set_color(BORDER)
            ax.tick_params(colors=INK, labelsize=8)
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            st.pyplot(fig, clear_figure=True)
            tail_note = (" The red tail is their recent silence."
                         if tail0 else "")
            st.markdown(f'<p class="prov">Flights per month up to the scoring date '
                        f'(July 2018).{tail_note}</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------- grid
with tab_g:
    st.markdown("### Where everyone stands")
    summary = (seg.groupby("segment")
               .agg(members=("p_churn", "size"), avg_risk=("p_churn", "mean"),
                    at_stake=("annual_rate", "sum"),
                    expected_loss=("expected_loss", "sum"))
               .reindex(list(ACTIONS.keys())))
    summary["what we do"] = [ACTIONS[s] for s in summary.index]
    st.dataframe(
        summary.reset_index(), hide_index=True,
        column_config={
            "segment": "Segment",
            "members": st.column_config.NumberColumn("Members", format="%d"),
            "avg_risk": st.column_config.NumberColumn("Avg risk", format="%.3f"),
            "at_stake": st.column_config.NumberColumn("$/yr at stake", format="$%.0f"),
            "expected_loss": st.column_config.NumberColumn(
                "Expected loss/yr", format="$%.0f"),
        })
    st.markdown(
        "**Why 10,170 members get nothing:** proactive contact to happy customers "
        "can backfire - a published field experiment saw churn RISE from 6% to 10% "
        "when a firm proactively contacted its base (Ascarza et al. 2016). Leaving "
        "the healthy base alone is a decision, not an omission.")
    st.markdown(
        '<p class="prov">Not shown above: 564 win-back members (no flights for 12+ '
        'months before scoring; separate reactivation track) and 971 promo-2018 '
        'members (own onboarding program; 115 already cancelled).</p>',
        unsafe_allow_html=True)

# ---------------------------------------------------------------- evidence
with tab_e:
    st.markdown("### Why trust this")
    e1, e2 = st.columns(2)
    with e1:
        # features-report.txt: clean 0.660 vs contaminated 0.889 (leak experiment)
        fig, ax = plt.subplots(figsize=(5, 2.8))
        bars = ax.barh(["Honest model", "Model allowed to cheat"], [0.660, 0.889],
                       color=[INK_STRONG, RISK], height=0.5)
        ax.set_xlim(0.5, 1.0)
        ax.bar_label(bars, fmt="%.3f", color=INK, fontsize=9, padding=4)
        ax.set_xlabel("ranking accuracy (ROC-AUC), backtest", fontsize=8, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=9)
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        st.pyplot(fig, clear_figure=True)
        st.markdown(
            '<p class="prov">We deliberately trained a second model WITH future '
            'information (the leak experiment). It scores 0.889 and would collapse '
            'in production. Our number is the honest 0.707 (final model) - the gap '
            'is what cheating is worth on this data.</p>', unsafe_allow_html=True)
    with e2:
        sc = seg.sort_values("p_churn", ascending=False)
        caught = np.cumsum(sc["label_d4"].values) / sc["label_d4"].sum()
        depth = np.arange(1, len(sc) + 1)
        fig, ax = plt.subplots(figsize=(5, 2.8))
        ax.plot(depth, caught, color=INK_STRONG, linewidth=1.6)
        ax.plot(depth, depth / len(sc), color=MUTED, linewidth=1.2, linestyle="--")
        ax.axvline(581, color=RISK, linewidth=1)
        ax.set_xlim(0, 4000)
        ax.set_xlabel("list depth (members contacted)", fontsize=8, color=INK)
        ax.set_ylabel("share of churners caught", fontsize=8, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8)
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        st.pyplot(fig, clear_figure=True)
        st.markdown(
            '<p class="prov">Backtest on Jul-Dec 2018 outcomes: the solid line is '
            'the model-ranked list; dashed is random calling. Red line = the 581 '
            'list at default settings.</p>', unsafe_allow_html=True)

    st.markdown("### The old VIP list vs this list")
    samp = seg.sample(2500, random_state=42)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.scatter(samp["clv_rank"], samp["new_rank"], s=4, color=MUTED, alpha=0.5)
    vips = seg[(seg["risk"] == "HIGH")].nlargest(10, "clv")
    ax.scatter(vips["clv_rank"], vips["new_rank"], s=24, color=RISK)
    ax.set_xlabel("rank by lifetime spend (the current VIP list)", fontsize=8, color=INK)
    ax.set_ylabel("rank by money-at-risk (this tool)", fontsize=8, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    st.pyplot(fig, clear_figure=True)
    st.markdown(
        '<p class="prov">Rank correlation 0.469: the two lists genuinely disagree. '
        'Red dots: the ten highest-lifetime-spend members currently at high churn '
        'risk - 97% of the priority list is invisible to the CLV top-500.</p>',
        unsafe_allow_html=True)

    st.markdown("### What this tool cannot see (and what catches it)")
    st.markdown(
        "Member **112142** (Thunder Bay, Aurora, $16,273 lifetime) flew normally "
        "into April 2018, then stopped without cancelling. The model scored him "
        "**1.3% risk** in July - and he churned. Abrupt stoppers with healthy "
        "histories give a behavior-only model nothing to read. The mitigation is "
        "cadence: the October re-score sees his 6 months of silence and flags him. "
        "This is the known blind spot, stated rather than hidden.")
