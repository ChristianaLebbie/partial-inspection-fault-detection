import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import core
from study_results import overview

from sensor_comparison import show

ctx = st.session_state["ctx"]
st.html(f"""
<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;background:linear-gradient(108deg,#10263a,#114854);color:#fff;border-radius:14px;padding:18px 24px;border-left:5px solid #36d6b0">
<div><div style="color:#9de7dd;font-size:12px;letter-spacing:2px;font-weight:700">METROPT-3 &nbsp; / &nbsp; RECORDED REPLAY</div>
<div style="font-size:26px;font-weight:650">APU-01 &nbsp; Air compressor</div></div>
<div style="text-align:right;font-variant-numeric:tabular-nums"><div style="font-size:20px;font-weight:600">{ctx['clock']:%d %b %Y · %H:%M}</div>
<div style="color:#b1e6ea;font-size:14px">{ctx['event']} &nbsp; / &nbsp; Schedule {ctx['seed']+1}</div></div></div>
""")
operations, inspection, studies = st.tabs(["Machine overview", "Sensor comparison", "Study results"])
with inspection:
    show()
with studies:
    overview()
with operations:
    ctx = st.session_state["ctx"]; d, info, clock, m = ctx["d"], ctx["info"], ctx["clock"], ctx["method"]
    now = d[d.time <= clock]
    if now.empty:
        st.info("Waiting for the first inspection.", icon=":material/schedule:")
        st.stop()
    last = now.iloc[-1]
    risk = float(last[f"risk_{m}"])
    state, icon, color = core.status_of(risk, bool(last[f"alarm_{m}"]))
    ep = core.episodes(d, m, until=clock)
    acks = st.session_state.get("acks", {})
    prefix = f"{ctx['event']}|{ctx['seed']}|{m}|{ctx['fa']}|"
    open_n = sum(1 for s in ep.start if not acks.get(prefix + str(s), {}).get("ack")) if len(ep) else 0
    active = ep[ep.end >= last.time] if len(ep) else ep
    sens = core.sensors()
    fresh = sum(not np.isnan(last[f"seen_{s}"]) for s in sens)

    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(state, icon=icon, color=color)
        st.badge(core.METHODS[m], icon=":material/rule:", color="blue")
        st.badge(f"{ctx['fa']:g} false alarm/day budget", icon=":material/tune:", color="gray")


    with st.container(horizontal=True):
        st.metric("Risk index", f"{risk:.2f}", border=True, height="stretch",
                  chart_data=d[(d.time > clock - pd.Timedelta("6h")) & (d.time <= clock)][f"risk_{m}"].clip(upper=2).round(3).tolist(),
                  chart_type="area")
        st.metric("Active alarm since", f"{active.start.iloc[0]:%H:%M}" if len(active) else "—", border=True, height="stretch")
        st.metric("Open alarms", open_n, border=True, height="stretch")

        st.metric("Sensors read now", f"{fresh} / {len(sens)}", border=True, height="stretch")

    if state == "Alarm":
        onset = f" since {active.start.iloc[0]:%H:%M}" if len(active) else ""
        st.warning(f"Replay alarm{onset} · The model signals a possible air leak in the recorded compressor data.",
                   icon=":material/notification_important:")

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Risk trend**")
            st.space("stretch")
            win = st.segmented_control("Window", ["24 h", "48 h", "7 days", "All"], default="48 h", key="mon_win",
                                       label_visibility="collapsed") or "48 h"
            rec = st.toggle("Maintenance record", value=True, key="mon_rec")
        span = {"24 h": pd.Timedelta("24h"), "48 h": pd.Timedelta("48h"), "7 days": pd.Timedelta("7D")}.get(win)
        start = max(d.time.min(), clock - span) if span is not None else d.time.min()
        w = d[(d.time >= start) & (d.time <= clock)][["time", f"risk_{m}"]].rename(columns={f"risk_{m}": "risk"})
        w["risk"] = w.risk.clip(lower=1e-3)
        dom = [start.to_pydatetime(), clock.to_pydatetime()]
        layers = []
        la, lb = info["leak"]
        if rec and lb > start and la < clock:
            layers.append(alt.Chart(pd.DataFrame({"a": [max(la, start)], "b": [min(lb, clock)]}))
                          .mark_rect(opacity=0.18, color="#ef4444").encode(x="a:T", x2="b:T"))
        layers.append(alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[4, 4], color="#ef4444").encode(y="y:Q"))
        layers.append(alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[2, 4], color="#f59e0b").encode(y="y:Q"))
        layers.append(alt.Chart(w).mark_area(line={"color": "#3b82f6"}, color="#3b82f6", opacity=0.25).encode(
            x=alt.X("time:T", title=None, scale=alt.Scale(domain=dom)),
            y=alt.Y("risk:Q", scale=alt.Scale(type="log", domain=[1e-3, 10]), title="Risk index"),
            tooltip=[alt.Tooltip("time:T", format="%b %d %H:%M"), alt.Tooltip("risk:Q", format=".2f")]))
        st.altair_chart(alt.layer(*layers).properties(height=260), alt="Risk index over time with watch and alarm levels")

    left, right = st.columns([3, 2])
    with left.container(border=True, height="stretch"):
        st.markdown("**Recent alarms**")
        if ep.empty:
            st.caption("None")
        else:
            rec_tab = ep.sort_values("start", ascending=False).head(6)
            st.dataframe(pd.DataFrame({
                "Start": rec_tab.start, "Duration (min)": ((rec_tab.end - rec_tab.start).dt.total_seconds() / 60).astype(int),
                "Peak risk": rec_tab.peak.round(2),
                "State": ["acknowledged" if acks.get(prefix + str(s), {}).get("ack") else "open" for s in rec_tab.start]}),
                hide_index=True, alt="Most recent alarm episodes",
                column_config={"Start": st.column_config.DatetimeColumn(format="MMM D, HH:mm")})
            st.page_link("app_pages/alarms.py", label="Alarm log", icon=":material/arrow_forward:")
    with right.container(border=True, height="stretch"):
        st.markdown("**Sensor groups**")
        rows = []
        for g, cols in core.groups().items():
            seen = now[now.measured.str.contains(g, regex=False)]
            t = seen.time.iloc[-1] if len(seen) else None
            rows.append({"Group": g, "Last read": t,
                         "Age (min)": None if t is None else int((last.time - t).total_seconds() / 60),
                         "Now": "measured" if g in last.measured else "from history"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, alt="When each sensor group was last measured",
                     column_config={"Last read": st.column_config.DatetimeColumn(format="HH:mm")})
        st.page_link("app_pages/sensors.py", label="All sensors", icon=":material/arrow_forward:")
    st.markdown("**Replay presets**")
    for i, (col, label) in enumerate(zip(st.columns(4), core.JUMPS), 1):
        col.button(f"{i}. {label}", width="stretch", key=f"guide_{i}",
                   on_click=st.session_state.update, kwargs={"guided_jump": label})

