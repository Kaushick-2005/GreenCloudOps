"""GreenCloudOps dashboard — written for the cluster administrator (plain language, no ML jargon on the main pages)."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from greencloudops.assistant import EXAMPLES, Assistant
from greencloudops.config import ROOT, load_config
from greencloudops.fleet import FleetManager
from greencloudops.humanize import clock_label, plain_dice, plain_shap

st.set_page_config(page_title="GreenCloudOps", page_icon="🌱", layout="wide")
cfg = load_config()
BASE = pd.Timestamp("2026-01-05")          # a Monday; minute 0 = Monday 00:00
RES = ROOT / "results"
STATUS_STYLE = {"unexpected": "error", "scale_up": "warning", "scale_down": "info", "ok": "success"}


def dt(m):
    return BASE + pd.to_timedelta(m, unit="m")


# ------------------------------------------------------------------ session state
if "fleet" not in st.session_state:
    with st.spinner("Loading models and building the demo cluster…"):
        st.session_state.fleet = FleetManager.build(cfg)
        st.session_state.fleet.tick()
        st.session_state.bot = Assistant(st.session_state.fleet, cfg)
        st.session_state.chat = [{"role": "assistant", "content": "Hi! I'm the GreenCloudOps assistant. I can explain recommendations, show tomorrow's plan, report savings, "
                                  "simulate “what if” traffic and prepare changes for your approval. Ask me anything about the cluster."}]
fleet: FleetManager = st.session_state.fleet
bot: Assistant = st.session_state.bot


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🌱 GreenCloudOps")
    st.caption("Predict demand → right-size CPU & memory → you approve")
    st.metric("Simulated time", fleet.now_label())
    c1, c2, c3 = st.columns(3)
    if c1.button("+5 min"):
        fleet.advance(5)
    if c2.button("+1 h"):
        fleet.advance(60)
    if c3.button("+6 h"):
        fleet.advance(360)
    opts = list(range(fleet.hist, fleet.total - 1, 30))
    pick = st.select_slider("Jump to time", options=opts, value=min(opts, key=lambda m: abs(m - fleet.now)), format_func=clock_label)
    if pick != min(opts, key=lambda m: abs(m - fleet.now)):
        fleet.set_clock(pick)
        fleet.tick()
    st.divider()
    st.subheader("Try an unexpected surge")
    sa = st.selectbox("Application", fleet.apps(), format_func=fleet.label)
    sf = st.slider("Traffic multiplier", 1.5, 5.0, 3.0, 0.5)
    if st.button("🚨 Simulate surge now"):
        fleet.inject_surge(sa, sf)
        fleet.tick()
    st.divider()
    st.caption(f"Approval mode: **{cfg['approval']['mode']}**  ·  Assistant: **{bot.backend()}**")
    st.caption("Demo data is simulated (illustrative apps, realistic weekly shapes).")
    if st.button("Reset demo"):
        for k in ("fleet", "bot", "chat"):
            st.session_state.pop(k, None)
        st.rerun()

page = st.sidebar.radio("Page", ["📊 Overview", "🔍 App details", "✅ Approvals", "💬 Assistant", "📈 Evidence", "❓ Help"], label_visibility="collapsed")


def banner(status: str, text: str):
    getattr(st, STATUS_STYLE[status])(text)


def proposal_buttons(p: dict, key: str):
    a, b, _ = st.columns([1, 1, 4])
    if a.button("✅ Approve & apply", key=f"ap{key}{p['id']}"):
        fleet.approve(p["id"])
        st.rerun()
    if b.button("✖ Reject", key=f"rj{key}{p['id']}"):
        fleet.reject(p["id"])
        st.rerun()


# ================================================================== OVERVIEW
if page.startswith("📊"):
    st.header(f"Cluster overview — {fleet.now_label()}")
    s = fleet.summary()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Applications watched", s["apps"])
    k2.metric("CPU in use now", f"{s['cpu_in_use']:.1f} cores", f"{s['cpu_allocated']:.1f} allocated", delta_color="off")
    k3.metric("CPU we recommend", f"{s['cpu_recommended']:.1f} cores", f"{s['cpu_recommended'] - s['cpu_allocated']:+.1f} vs allocated", delta_color="inverse")
    k4.metric("Waiting for your approval", s["pending"])
    if s["unexpected"]:
        st.error("🚨 **Unexpected surge** on " + ", ".join(fleet.label(a) for a in s["unexpected"]) + ". Traffic is far above what is normal for this time — see Approvals.")
    elif s["pending"]:
        st.warning(f"{s['pending']} change(s) are waiting for your decision on the **Approvals** page.")

    st.subheader("Applications")
    recs = fleet.recommend_all()
    cols = st.columns(2)
    for i, (app, r) in enumerate(recs.items()):
        with cols[i % 2].container(border=True):
            st.markdown(f"### {r['label']}")
            st.caption(r["kind"])
            banner(r["status"], r["headline"])
            for res, name in (("cpu", "CPU (cores)"), ("memory", "Memory (GiB)")):
                x = r[res]
                m1, m2, m3 = st.columns(3)
                m1.metric(f"{name} in use", f"{x['usage_now']:.1f}")
                m2.metric("Allocated now", f"{x['current']:.1f}")
                m3.metric("Recommended", f"{x['recommended_amount']:.1f}")
            st.caption(f"💡 {r['cpu']['action_text']}  ·  {r['context_meaning']}")

    st.subheader("Last 24 hours: GreenCloudOps vs fixed capacity")
    rep = fleet.day_report()
    sv, tt = rep["savings_pct"], rep["totals"]
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Energy", f"{tt['greencloudops']['energy_kwh']:.1f} kWh", f"{-sv['energy_kwh']:+.0f}% vs fixed", delta_color="inverse")
    r2.metric("Cost", f"${tt['greencloudops']['cost_usd']:.0f}", f"{-sv['cost_usd']:+.0f}% vs fixed", delta_color="inverse")
    r3.metric("Carbon", f"{tt['greencloudops']['carbon_kg']:.2f} kg", f"{-sv['carbon_kg']:+.0f}% vs fixed", delta_color="inverse")
    r4.metric("Minutes at risk of slow responses", f"{tt['greencloudops']['sla_risk_minutes_pct']:.1f}%", f"fixed: {tt['static']['sla_risk_minutes_pct']:.1f}%", delta_color="off")
    st.caption("“Fixed” = capacity set once at last week's busy level (95th percentile) and never changed — today's common practice. "
               "Figures come from the simulated cluster using the cost/energy assumptions in config/config.yaml; they are not a promise for your cloud bill.")

# ================================================================== APP DETAILS
elif page.startswith("🔍"):
    app = st.selectbox("Application", fleet.apps(), format_func=lambda a: f"{fleet.label(a)} — {fleet.kind(a)}")
    r = fleet.recommend(app)
    st.header(f"{r['label']} at {fleet.now_label()}")
    banner(r["status"], r["headline"] + "  " + r["context_meaning"].capitalize() + ".")
    pat = r["pattern"]
    if pat["typical_for_this_time"] == pat["typical_for_this_time"]:
        st.caption(f"Normal peak for this time (same weekday, earlier weeks): {pat['typical_for_this_time']:.1f} cores · last 5 minutes: {pat['actual_recent_peak']:.1f} cores "
                   f"({pat['ratio']:.1f}× normal).")

    tab_cpu, tab_mem = st.tabs(["CPU", "Memory"])
    for tab, res, ylab in ((tab_cpu, "cpu", "CPU (cores)"), (tab_mem, "memory", "Memory (GiB)")):
        with tab:
            fr = fleet.chart_frames(app, res)
            plan = fleet.daily_plan(app, res)
            x = r[res]
            act = fr["actual"].iloc[::5].assign(series="Actual usage (last 24 h)", time=lambda d: dt(d["minute"]))
            parts = [act[["time", "value", "series"]]]
            band = pd.DataFrame()
            if not plan.empty:
                exp = fr["expected"].assign(time=lambda d: dt(d["minute"]), series="Expected usage (typical for this weekday)")
                parts.append(exp.rename(columns={"expected": "value"})[["time", "value", "series"]])
                band = exp.rename(columns={"low": "lo", "high": "hi"})[["time", "lo", "hi"]]
                pl = plan.assign(time=lambda d: dt(d["minute"] - 30), value=plan["planned"], series="Planned capacity (next 24 h)")
                parts.append(pl[["time", "value", "series"]])
            alloc = pd.DataFrame({"time": [dt(fleet.now - 1440), dt(fleet.now + 1440)], "value": [x["current"]] * 2, "series": "Allocated right now"})
            parts.append(alloc)
            long = pd.concat(parts, ignore_index=True)
            domain = ["Actual usage (last 24 h)", "Expected usage (typical for this weekday)", "Planned capacity (next 24 h)", "Allocated right now"]
            color = alt.Color("series:N", scale=alt.Scale(domain=domain, range=["#1f77b4", "#7f7f7f", "#2ca02c", "#d62728"]), legend=alt.Legend(title=None, orient="bottom"))
            base = alt.Chart(long).encode(x=alt.X("time:T", title="Time"), y=alt.Y("value:Q", title=ylab), color=color,
                                          tooltip=["series", alt.Tooltip("time:T", format="%a %H:%M"), alt.Tooltip("value:Q", format=".1f")])
            lines = base.transform_filter(alt.datum.series != "Planned capacity (next 24 h)").mark_line(strokeWidth=2)
            steps = base.transform_filter(alt.datum.series == "Planned capacity (next 24 h)").mark_line(interpolate="step-after", strokeWidth=2.5)
            layers = [lines, steps]
            if not band.empty:
                layers.insert(0, alt.Chart(band).mark_area(opacity=0.15, color="#7f7f7f").encode(x="time:T", y="lo:Q", y2="hi:Q"))
            layers.append(alt.Chart(pd.DataFrame({"time": [dt(fleet.now)]})).mark_rule(color="black", strokeDash=[4, 4]).encode(x="time:T"))
            st.altair_chart(alt.layer(*layers).properties(height=340, title=f"{ylab}: what happened, what is normal, and the capacity we plan"), width="stretch")
            st.caption("Black dashed line = now. Blue = actual usage. Grey = what is normal for this weekday (band = range across earlier weeks). "
                       "Green steps = capacity we plan for each hour. Red = capacity allocated right now.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Forecast, next 5 minutes", f"{x['predicted_peak_cores']:.1f} {x['unit']}", f"likely range {x['interval_90'][0]:.1f}–{x['interval_90'][1]:.1f}", delta_color="off")
            c2.metric("Allocated now", f"{x['current']:.1f} {x['unit']}")
            c3.metric("Recommended", f"{x['recommended_amount']:.1f} {x['unit']}", x["action_text"].split(":")[0], delta_color="off")

    st.subheader("Why this recommendation?")
    ex = fleet.explain(app)
    st.markdown(f"**Mode: {ex['context_label']}** — {ex['context_meaning']}.")
    for line in plain_shap(ex["cpu"]["shap"], "cores"):
        st.markdown("• " + line)
    st.caption("These come from SHAP: how much each recent signal moved the forecast compared with an average moment.")
    if st.button("🔮 What would change this recommendation? (what-if scenarios)"):
        d = fleet.explain(app, dice=True)["cpu"]
        st.markdown("**To get a lower forecast:**")
        for line in plain_dice(d["dice_lower"], "cores", "lower"):
            st.markdown("• " + line)
        st.markdown("**To get a much higher forecast:**")
        for line in plain_dice(d["dice_higher"], "cores", "higher"):
            st.markdown("• " + line)
        st.caption("Indicative only: DiCE varies signals independently, which real traffic does not.")
    with st.expander("Technical details (scores of every candidate allocation)"):
        c = ex["cpu"]
        st.write("Weights used in this mode:", {k: round(v, 2) for k, v in c["weights"].items()})
        cd = pd.DataFrame(c["candidates"]).rename(columns={"cores": "allocation", "score": "CA-SPTS score"})
        st.altair_chart(alt.Chart(cd).mark_line(point=True).encode(x=alt.X("allocation:Q", title="Candidate allocation (cores)"), y=alt.Y("CA-SPTS score:Q", title="Score (higher is better)")), width="stretch")
        st.dataframe(cd.round(3), width="stretch")
    pend = [p for p in fleet.pending() if p["app"] == app]
    for p in pend:
        st.subheader(f"Proposal #{p['id']} is waiting")
        st.write(f"CPU {p['cpu']['from']:.1f} → **{p['cpu']['to']:.1f}** cores · memory {p['memory']['from']:.1f} → **{p['memory']['to']:.1f}** GiB")
        proposal_buttons(p, "d")

# ================================================================== APPROVALS
elif page.startswith("✅"):
    st.header("Approvals")
    st.write("GreenCloudOps never changes capacity on its own (mode: **" + cfg["approval"]["mode"] + "**). Review each proposal and decide.")
    pend = fleet.pending()
    if not pend:
        st.success("Nothing is waiting for approval.")
    for p in sorted(pend, key=lambda p: (not p["urgent"], p["id"])):
        with st.container(border=True):
            st.markdown(f"### {'🚨 ' if p['urgent'] else ''}#{p['id']} · {p['label']}  ·  proposed {p['created']}")
            st.write(p["reason"])
            a, b = st.columns(2)
            a.metric("CPU (cores)", f"{p['cpu']['to']:.1f}", f"{p['cpu']['to'] - p['cpu']['from']:+.1f} from {p['cpu']['from']:.1f}", delta_color="off")
            b.metric("Memory (GiB)", f"{p['memory']['to']:.1f}", f"{p['memory']['to'] - p['memory']['from']:+.1f} from {p['memory']['from']:.1f}", delta_color="off")
            proposal_buttons(p, "a")
    st.subheader("Decided")
    done = [p for p in fleet.proposals if p["status"] in ("approved", "rejected")]
    if done:
        st.dataframe(pd.DataFrame([{"#": p["id"], "App": p["label"], "Status": p["status"], "By": p["decided_by"], "When": p.get("decided"),
                                    "CPU": f"{p['cpu']['from']:.1f}→{p['cpu']['to']:.1f}", "Memory": f"{p['memory']['from']:.1f}→{p['memory']['to']:.1f}"} for p in done]), width="stretch", hide_index=True)
    else:
        st.caption("No decisions yet.")
    with st.expander("Audit log"):
        st.dataframe(pd.DataFrame(fleet.log[::-1]), width="stretch", hide_index=True) if fleet.log else st.caption("Empty.")

# ================================================================== ASSISTANT
elif page.startswith("💬"):
    st.header("Ask the assistant")
    st.caption("Answers come from the live forecasts and plans. It can prepare changes, but only you can approve them (say “approve #3” or use the Approvals page).")
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    st.write("Try:")
    cols = st.columns(4)
    clicked = None
    for i, e in enumerate(EXAMPLES[:8]):
        if cols[i % 4].button(e, key=f"ex{i}"):
            clicked = e
    q = st.chat_input("Ask about usage, forecasts, savings, or request a change…") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        ans = bot.ask(q)
        st.session_state.chat.append({"role": "assistant", "content": ans["answer"]})
        st.rerun()

# ================================================================== EVIDENCE
elif page.startswith("📈"):
    st.header("Evidence: how well does it work?")
    st.info("These results come from a **simulated** cluster (weekly workloads for 4 illustrative apps, 40 runs). They test the method; they are not measurements from a real data centre. "
            "Read them honestly: in this simulation GreenCloudOps is much better than fixed capacity, but **not** better than a well-tuned fixed-headroom rule or HPA on every measure.")
    f = RES / "summary_pm.csv"
    if not f.exists():
        st.warning("No results yet. Run `make all` in the project folder.")
    else:
        names = {"policy": "Method", "sla_violation_pct": "Minutes at risk of slow responses (%)", "saturation_pct": "Minutes out of capacity (%)", "reliability_pct": "Work served (%)",
                 "mean_utilisation_pct": "Average utilisation (%)", "waste_pct": "Wasted capacity (%)", "energy_kwh": "Energy (kWh)", "cost_usd": "Cost (USD)", "carbon_kg": "Carbon (kg)"}
        df = pd.read_csv(f)
        df["policy"] = df["policy"].map({"static": "Fixed capacity", "hpa": "Kubernetes HPA", "vpa": "Kubernetes VPA", "pred_only": "Forecast only", "pred_headroom": "Forecast + fixed margin",
                                          "static_spts": "Fixed-weight score", "ca_spts": "GreenCloudOps (context-adaptive)"})
        st.dataframe(df[list(names)].rename(columns=names), width="stretch", hide_index=True)
        st.caption("Lower is better except 'Work served' and 'Average utilisation'. ± = spread across runs.")
        caps = {"fig1": "Policy comparison", "fig2": "Energy vs slow-response risk", "fig3": "Example: demand vs allocation", "fig4": "How often each mode is used", "fig5": "Ablation: what each ingredient contributes", "fig6": "Same-risk comparison (risk-budget sweep)"}
        for fp in sorted((RES / "figures").glob("*.png")):
            st.image(str(fp), caption=caps.get(fp.stem[:4], fp.stem))
        for name in ("prediction_metrics.csv", "stats.csv", "ablation.csv", "sweep.csv"):
            if (RES / name).exists():
                with st.expander(name):
                    st.dataframe(pd.read_csv(RES / name), width="stretch")
        if (RES / "report.md").exists():
            with st.expander("Full auto-generated report"):
                st.markdown((RES / "report.md").read_text(encoding="utf-8"))

# ================================================================== HELP
else:
    st.header("How to read this dashboard")
    st.markdown("""
**What the system does.** It learns each application's usual daily and weekly traffic, forecasts the next few minutes, and recommends how much CPU and memory
each application needs — instead of keeping a large fixed amount all day. When something looks unusual (an unexpected rush) it asks you to approve more capacity quickly.

| Term | Meaning |
|---|---|
| **Allocated now** | CPU/memory currently reserved for the app. |
| **Recommended** | What GreenCloudOps suggests for the next 5 minutes. |
| **Expected / normal** | Usage at this time on the same weekday in earlier weeks. |
| **Planned capacity** | Hour-by-hour capacity for the next 24 hours from that normal pattern. |
| **Mode** | 🟠 Rapid rise, 🔴 Busy, 🟢 Normal, 🔵 Quiet. The mode sets how much safety margin is kept (busy = more, quiet = less) and what matters most (speed, cost, energy). |
| **Unexpected surge** | Recent traffic is ≥ 1.5× what is normal for this time. |
| **Minutes at risk** | Minutes where usage exceeded 80% of the allocation (responses may slow down). |

**Your role.** Nothing is applied until you approve it (Approvals page or chat: “approve #3”). In config you can allow automatic scale-ups only (`approval.mode: auto_scale_up`).

**Demo controls (left).** Move the simulated clock, or simulate an unexpected surge to see the alert, the urgent proposal and the assistant's answer.
""")
