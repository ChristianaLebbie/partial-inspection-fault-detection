import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; d, info, clock, m = ctx["d"], ctx["info"], ctx["clock"], ctx["method"]
now = d[d.time <= clock]
if now.empty:
    st.info("No inspections yet at this time. Move the system clock forward.", icon=":material/schedule:")
    st.stop()
last = now.iloc[-1]
risk = float(last[f"risk_{m}"])
state, icon, color = core.status_of(risk if not last[f"alarm_{m}"] else max(risk, 1.0))
st.caption(f"Air compressor (APU) of a metro train · {core.METHODS[m]} · "
           f"{ctx['fa']:g} false alarm(s) per day allowed · system clock {clock:%b %d %Y, %H:%M}")

ep = core.episodes(d, m, until=clock)
active = ep[(ep.end >= last.time)] if len(ep) else ep
day = now[now.time > clock - pd.Timedelta("24h")]

with st.container(horizontal=True):
    st.metric("Status", state, border=True, height="stretch")
    st.metric("Risk index", f"{risk:.2f}", border=True, height="stretch",
              help="Fault score divided by the alarm threshold of the selected rule. Alarm at 1 or more, watch from 0.5.")
    st.metric("Alarm active since", f"{active.start.iloc[0]:%b %d, %H:%M}" if len(active) else "no active alarm",
              border=True, height="stretch")
    st.metric("Alarm episodes, last 24 h", len(ep[ep.end > clock - pd.Timedelta("24h")]) if len(ep) else 0,
              border=True, height="stretch")
    st.metric("Inspections, last 24 h", len(day), border=True, height="stretch")

if state == "Alarm":
    st.error(f"The {core.METHODS[m].lower()} is raising an alarm. Inspect the air system of the compressor "
             "(pipes, valves and seals) for a leak.", icon=":material/error:", title="Alarm")
elif state == "Watch":
    st.warning("The risk index is rising but is still below the alarm level.", icon=":material/warning:", title="Watch")
else:
    st.success("No sign of a fault in the latest inspections.", icon=":material/check_circle:", title="Normal")

left, right = st.columns([3, 2])
with left:
    with st.container(border=True):
        st.markdown("**Risk over the last 48 hours**")
        w = d[(d.time > clock - pd.Timedelta("48h")) & (d.time <= clock)][["time", f"risk_{m}"]].rename(columns={f"risk_{m}": "risk"})
        w["risk"] = w.risk.clip(lower=1e-3)
        show_rec = st.toggle("Show maintenance record (for evaluation only)", value=True, key="mon_rec",
                             help="The reported leak period. A plant would not know this in real time.")
        dom = [(clock - pd.Timedelta("48h")).to_pydatetime(), clock.to_pydatetime()]
        layers = []
        la, lb = info["leak"]
        if show_rec and lb > dom[0] and la < dom[1]:
            layers.append(alt.Chart(pd.DataFrame({"a": [max(la, pd.Timestamp(dom[0]))], "b": [min(lb, pd.Timestamp(dom[1]))]}))
                          .mark_rect(opacity=0.15, color="#d62728").encode(x="a:T", x2="b:T"))
        layers.append(alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[4, 4], color="#d62728").encode(y="y:Q"))
        layers.append(alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[2, 4], color="#e0a030").encode(y="y:Q"))
        layers.append(alt.Chart(w).mark_line(color=core.COLORS[core.METHODS[m]], strokeWidth=1.5).encode(
            x=alt.X("time:T", title=None, scale=alt.Scale(domain=dom)),
            y=alt.Y("risk:Q", scale=alt.Scale(type="log", domain=[1e-3, 10]), title="Risk index (log scale)"),
            tooltip=[alt.Tooltip("time:T", format="%b %d %H:%M"), alt.Tooltip("risk:Q", format=".2f")]))
        st.altair_chart(alt.layer(*layers).properties(height=260),
                        alt="Risk index over the last 48 hours with the watch level at 0.5 and the alarm level at 1")
        st.caption("Red dashed line: alarm level. Orange dotted line: watch level. Shaded: reported leak.")
with right:
    with st.container(border=True, height="stretch"):
        st.markdown("**Latest inspection**")
        st.markdown(f":material/schedule: {last.time:%b %d, %H:%M}  \n:material/sensors: Measured: **{last.measured}**")
        sens = [c[len("seen_"):] for c in d.columns if c.startswith("seen_")]
        fresh = [s for s in sens if not np.isnan(last[f"seen_{s}"])]
        carried = [s for s in sens if np.isnan(last[f"seen_{s}"]) and not np.isnan(last[f"last_{s}"])]
        st.metric("Sensors read now", f"{len(fresh)} of {len(sens)}")
        st.metric("Sensors known only from an earlier reading", len(carried),
                  help="Unmeasured now. The system uses each one's last earlier reading instead of ignoring it.")
        ages = [last[f"stale_{s}"] for s in carried]
        if ages:
            st.caption(f"Their last readings are {int(np.nanmin(ages))} to {int(np.nanmax(ages))} inspections old.")
        st.page_link("app_pages/sensors.py", label="Open sensor view", icon=":material/arrow_forward:")
