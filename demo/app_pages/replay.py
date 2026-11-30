import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; d, info, clock = ctx["d"], ctx["info"], ctx["clock"]
la, lb = info["leak"]
st.caption(f"Leak {ctx['event']}, schedule {ctx['seed'] + 1}, {ctx['fa']:g} false alarm(s) per day allowed. "
           "Move the system clock in the sidebar to replay the leak.")
shown = st.pills("Methods", list(core.METHODS.values()), default=list(core.METHODS.values()), selection_mode="multi",
                 key="cmp_methods")
lo, hi = ctx["lo"], ctx["hi"]
view_lo = max(pd.Timestamp(lo), la - pd.Timedelta("24h")); view_hi = min(pd.Timestamp(hi), lb + pd.Timedelta("12h"))
dom = [view_lo.to_pydatetime(), view_hi.to_pydatetime()]

cols = st.columns(3)
for col, (m, label) in zip(cols, core.METHODS.items()):
    delay, fa = core.detection(d, info, m, until=clock)
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{label}**")
        if clock < la:
            st.metric("Leak detected", "not started yet")
        elif delay is None:
            st.metric("Leak detected", "not yet" if clock < lb else "missed")
        else:
            st.metric("Leak detected", f"after {delay:.0f} min")
        st.caption(f"False alarm inspections so far: {fa}")

band = alt.Chart(pd.DataFrame({"a": [la], "b": [lb]})).mark_rect(opacity=0.15, color="#d62728").encode(x="a:T", x2="b:T")
st.subheader("Alarms over time", anchor=False)
al_rows = []
for m, label in core.METHODS.items():
    if label in shown:
        x = d[(d.time >= view_lo) & (d.time <= clock) & d[f"alarm_{m}"]]
        al_rows.append(pd.DataFrame({"time": x.time, "Method": label,
                                     "Kind": np.where(x.leak, "alarm during the leak", "false alarm (normal window)")}))
alarms = pd.concat(al_rows) if al_rows else pd.DataFrame(columns=["time", "Method", "Kind"])
firsts = alarms[alarms.Kind == "alarm during the leak"].groupby("Method", as_index=False).time.min()
order = [v for v in core.METHODS.values() if v in shown]
ticks = alt.Chart(alarms).mark_tick(thickness=2, size=22).encode(
    x=alt.X("time:T", title=None, scale=alt.Scale(domain=dom)),
    y=alt.Y("Method:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
    color=alt.Color("Kind:N", scale=alt.Scale(domain=["alarm during the leak", "false alarm (normal window)"],
                                              range=["#2f6fd6", "#e0803a"]), legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("time:T", format="%b %d %H:%M"), "Method:N", "Kind:N"])
first = alt.Chart(firsts).mark_point(shape="triangle-down", size=160, filled=True, color="#f2b705", stroke="#7a5c00",
                                     yOffset=-16).encode(x="time:T", y=alt.Y("Method:N", sort=order),
                                                         tooltip=[alt.Tooltip("time:T", title="first detection", format="%b %d %H:%M")])
st.altair_chart((band + ticks + first).properties(height=60 + 55 * max(1, len(order))),
                alt="Alarm times of the selected methods with the reported leak shaded and the first detection marked")
st.caption("Shaded: the reported air leak. Blue: alarms during the leak. Orange: false alarms. Yellow triangle: first "
           "alarm inside the leak.")

st.subheader("What the inspections saw", anchor=False)
sensors = [c[len("true_"):] for c in d.columns if c.startswith("true_")]
sensor = st.segmented_control("Sensor", sensors, default=sensors[0], format_func=core.nice, key="cmp_sensor") or sensors[0]
s = d[(d.time >= view_lo) & (d.time <= clock)][["time", f"true_{sensor}", f"seen_{sensor}"]]
s.columns = ["time", "true", "seen"]
true_line = alt.Chart(s).mark_line(color="#bbbbbb", strokeWidth=1).encode(
    x=alt.X("time:T", title=None, scale=alt.Scale(domain=dom)), y=alt.Y("true:Q", title=core.nice(sensor)))
seen_pts = alt.Chart(s.dropna()).mark_circle(size=18, color="#2f6fd6").encode(
    x="time:T", y="seen:Q", tooltip=[alt.Tooltip("time:T", format="%b %d %H:%M"), alt.Tooltip("seen:Q", format=".3f")])
st.altair_chart((band + true_line + seen_pts).properties(height=220),
                alt=f"{core.nice(sensor)}: full signal in grey and the readings actually measured as dots")
st.caption(f"Grey: the full signal, which no single inspection sees. Dots: readings actually measured "
           f"({s.seen.notna().mean() if len(s) else 0:.0%} of inspections). Between dots, AMA still knows the last "
           f"reading; current readings only does not.")

st.subheader("Over all three leaks and five schedules", anchor=False)
rows = []
for m, label in core.METHODS.items():
    res = []
    for ev in ["F2", "F3", "F4"]:
        for sd in range(5):
            dd, ii = core.run(ev, sd, ctx["fa"])
            dl, f = core.detection(dd, ii, m)
            res.append((dl, f / ii["test_days"]))
    det = [r[0] for r in res if r[0] is not None]
    rows.append({"Method": label, "Leaks detected": f"{len(det)} of {len(res)}",
                 "Mean delay (min)": round(float(np.mean(det)), 1) if det else None,
                 "False alarms per day": round(float(np.mean([r[1] for r in res])), 2)})
st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Detection results over all leaks and schedules")
st.caption("At 1 false alarm per day these are the thesis numbers. Mean delay is over detected leaks only. In the "
           "thesis the combined rule is compared with a current-readings model from the same run (31.3 minutes for "
           "both), so it is as fast as current readings alone, not faster.")
