"""Replay demo: fault detection on the MetroPT-3 metro compressor when each inspection measures only part of the sensors.

Run:  streamlit run demo/app.py
Data: demo/demo_runs.parquet and demo/demo_meta.json, made by demo/build_demo_data.py with the thesis protocol (no test data used for training
      or thresholds).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

st.set_page_config(page_title="Partial inspections demo", page_icon=":material/sensors:", layout="wide")

METHODS = {
    "current": "Current readings only",
    "ama": "AMA (current + last earlier readings)",
    "combined": "Combined alarm rule",
}
COLORS = {METHODS["current"]: "#8a8f98", METHODS["ama"]: "#e0803a", METHODS["combined"]: "#2f6fd6"}
WIN = pd.Timedelta("10min")


@st.cache_data
def load():
    here = Path(__file__).parent
    meta = json.loads((here / "demo_meta.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(here / "demo_runs.parquet")
    runs = {}
    for key, r in meta["runs"].items():
        ev, seed = key.split("_")
        part = df[(df.event == ev) & (df.seed == int(seed))].drop(columns=["event", "seed"]).reset_index(drop=True)
        runs[(ev, int(seed))] = dict(r, data=part, thr=dict(r["thr"], combined=tuple(r["thr"]["combined"])))
    return {"meta": meta["meta"], "runs": runs}


def ratio(score, thr):
    if np.isposinf(thr):
        return np.zeros_like(score)
    if np.isneginf(thr) or thr <= 0:
        return np.full_like(score, 10.0)
    return score / thr


def relative_scores(run):
    """Each method's score divided by its own alarm threshold: the alarm fires above 1."""
    d = run["data"]; t = run["thr"]; tc, th = t["combined"]
    return pd.DataFrame({
        "time": d.time,
        METHODS["current"]: ratio(d.score_current.to_numpy(), t["current"]),
        METHODS["ama"]: ratio(d.score_ama.to_numpy(), t["ama"]),
        METHODS["combined"]: np.maximum(ratio(d.score_current.to_numpy(), tc), ratio(d.score_history.to_numpy(), th)),
    })


def event_result(run, method, until=None):
    d = run["data"] if until is None else run["data"][run["data"].time <= until]
    la = pd.Timestamp(run["leak"][0]); al = d[f"alarm_{method}"]
    hit = d[al & d.leak]
    delay = max((hit.time.iloc[0] + WIN - la).total_seconds() / 60, 0) if len(hit) else None
    return delay, int((al & (d.label == 0)).sum())


data = load(); runs = data["runs"]

st.title("Fault detection with partial inspections")
st.caption("Replay of the real MetroPT-3 metro train air compressor with its recorded air leaks.")

with st.expander("What this demo shows", icon=":material/info:"):
    st.markdown(
        "Every ten minutes an inspection measures **only one of three sensor groups**: pressures, motor current "
        "and oil temperature, or valves and switches. The other sensors are unmeasured in that inspection.\n\n"
        "- **Current readings only** uses just what is measured now.\n"
        "- **AMA** also uses each sensor's last earlier reading, so a fault seen by a sensor that was not measured "
        "now is not lost.\n"
        "- **Combined alarm rule** raises an alarm if either a current-readings model or a history model alarms, "
        "with the false-alarm budget shared between them on earlier data.\n\n"
        "For each leak, the models are trained only on data recorded **before** the test period, and every alarm "
        "threshold is set on earlier normal data for about one false alarm per day. Nothing from the test period "
        "is used for training or for setting thresholds. The numbers are the same as in the thesis."
    )

with st.container(horizontal=True, vertical_alignment="bottom"):
    leak = st.segmented_control("Air leak", ["F2", "F3", "F4"], default="F3", key="leak")
    seed = st.selectbox("Inspection schedule", list(range(5)), format_func=lambda s: f"Schedule {s + 1}", key="seed")
    shown = st.pills("Methods", list(METHODS.values()), default=list(METHODS.values()), selection_mode="multi", key="methods")
leak = leak or "F3"
run = runs[(leak, seed)]; d = run["data"]
la, lb = pd.Timestamp(run["leak"][0]), pd.Timestamp(run["leak"][1])

lo = max(d.time.min(), la - pd.Timedelta("24h")); hi = min(d.time.max(), lb + pd.Timedelta("12h"))
lo, hi = lo.to_pydatetime(), hi.to_pydatetime()
until = st.slider("Replay up to", min_value=lo, max_value=hi, value=hi, step=pd.Timedelta("10min").to_pytimedelta(),
                  format="MMM D, HH:mm", key="until")
until = pd.Timestamp(until)

# --- status cards for the replayed period ---
cols = st.columns(3)
for col, (m, label) in zip(cols, METHODS.items()):
    delay, fa = event_result(run, m, until)
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{label}**")
        if until < la:
            st.metric("Leak detected", "not started yet")
        elif delay is None:
            st.metric("Leak detected", "not yet" if until < lb else "missed")
        else:
            st.metric("Leak detected", f"after {delay:.0f} min")
        st.caption(f"False alarms on normal windows in the replayed period: {fa}")

# --- score chart ---
rel = relative_scores(run)
rel = rel[(rel.time >= pd.Timestamp(lo)) & (rel.time <= until)]
long = rel.melt("time", var_name="Method", value_name="score").query("Method in @shown")
long["score"] = long.score.clip(lower=1e-3)
base = alt.Chart(long).encode(x=alt.X("time:T", title=None, scale=alt.Scale(domain=[lo, hi])))
leak_band = alt.Chart(pd.DataFrame({"a": [la], "b": [lb]})).mark_rect(opacity=0.15, color="#d62728").encode(x="a:T", x2="b:T")
leak_label = alt.Chart(pd.DataFrame({"a": [la], "t": ["reported leak"]})).mark_text(align="left", dx=4, dy=8, color="#d62728").encode(
    x="a:T", y=alt.value(0), text="t")
rule = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(strokeDash=[4, 4], color="#444").encode(y="y:Q")
lines = base.mark_line(strokeWidth=1.6).encode(
    y=alt.Y("score:Q", scale=alt.Scale(type="log"), title="Fault score ÷ alarm threshold (alarm above 1)"),
    color=alt.Color("Method:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())), legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("time:T", format="%b %d %H:%M"), "Method:N", alt.Tooltip("score:Q", format=".2f")])
st.subheader("Alarms over time")
al_rows = []
for m, label in METHODS.items():
    if label not in shown:
        continue
    dm = d[(d.time >= pd.Timestamp(lo)) & (d.time <= until) & d[f"alarm_{m}"]]
    al_rows.append(pd.DataFrame({"time": dm.time, "Method": label,
                                 "Kind": np.where(dm.leak, "alarm during the leak", "false alarm (normal window)")}))
alarms = pd.concat(al_rows) if al_rows else pd.DataFrame(columns=["time", "Method", "Kind"])
firsts = alarms[alarms.Kind == "alarm during the leak"].groupby("Method", as_index=False).time.min()
order = [v for v in METHODS.values() if v in shown]
ticks = alt.Chart(alarms).mark_tick(thickness=2, size=22).encode(
    x=alt.X("time:T", title=None, scale=alt.Scale(domain=[lo, hi])),
    y=alt.Y("Method:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
    color=alt.Color("Kind:N", scale=alt.Scale(domain=["alarm during the leak", "false alarm (normal window)"],
                                              range=["#2f6fd6", "#e0803a"]), legend=alt.Legend(orient="top", title=None)),
    tooltip=[alt.Tooltip("time:T", format="%b %d %H:%M"), "Method:N", "Kind:N"])
first = alt.Chart(firsts).mark_point(shape="triangle-down", size=160, filled=True, color="#f2b705", stroke="#7a5c00", yOffset=-16).encode(
    x="time:T", y=alt.Y("Method:N", sort=order), tooltip=[alt.Tooltip("time:T", title="first detection", format="%b %d %H:%M"), "Method:N"])
st.altair_chart((leak_band + ticks + first).properties(height=60 + 55 * max(1, len(order))),
                alt="Alarm times of the selected methods, with the reported leak shaded and the first detection marked")
st.caption("Shaded: the reported air leak. Blue marks: alarms during the leak. Orange marks: false alarms on normal "
           "windows. Yellow triangle: the first alarm inside the leak.")

with st.expander("Show the fault scores behind the alarms", icon=":material/show_chart:"):
    st.altair_chart((leak_band + rule + lines).properties(height=300),
                    alt="Fault scores of the selected methods over time, with the reported leak shaded and the alarm level at 1")
    st.caption("Each score is divided by its own alarm threshold, so the alarm fires above 1 for every method.")

# --- what the inspection actually saw ---
st.subheader("What the inspections saw")
sensors = [c[len("true_"):] for c in d.columns if c.startswith("true_")]
names = {s: s.replace("_mean", "").replace("_", " ") for s in sensors}
sensor = st.segmented_control("Sensor", sensors, default="TP2_mean", format_func=names.get, key="sensor") or "TP2_mean"
s = d[(d.time >= pd.Timestamp(lo)) & (d.time <= until)][["time", f"true_{sensor}", f"seen_{sensor}"]]
s.columns = ["time", "true", "seen"]
true_line = alt.Chart(s).mark_line(color="#bbbbbb", strokeWidth=1).encode(
    x=alt.X("time:T", title=None, scale=alt.Scale(domain=[lo, hi])), y=alt.Y("true:Q", title=names[sensor]))
seen_pts = alt.Chart(s.dropna()).mark_circle(size=18, color="#2f6fd6").encode(
    x="time:T", y="seen:Q", tooltip=[alt.Tooltip("time:T", format="%b %d %H:%M"), alt.Tooltip("seen:Q", format=".3f")])
st.altair_chart((leak_band + true_line + seen_pts).properties(height=220),
                alt=f"{names[sensor]}: full signal in grey and the readings the inspections actually measured as dots")
share_seen = s.seen.notna().mean() if len(s) else 0
st.caption(f"Grey: the full signal, which no single inspection sees. Dots: readings actually measured "
           f"({share_seen:.0%} of inspections in this period). Between dots, AMA still knows the last reading; "
           f"current readings only does not.")

# --- overall result, all leaks and schedules (thesis numbers) ---
st.subheader("Over all three leaks and five schedules")
rows = []
for m, label in METHODS.items():
    res = [event_result(r, m) + (r["test_days"],) for r in runs.values()]
    delays = [x[0] for x in res]
    rows.append({"Method": label,
                 "Leaks detected": f"{sum(x is not None for x in delays)} of {len(delays)}",
                 "Mean delay (min)": round(np.mean([x for x in delays if x is not None]), 1),
                 "False alarms per day": round(np.mean([x[1] / x[2] for x in res]), 2)})
st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Detection results of the three methods over all leaks and schedules")
st.caption("Mean delay is over detected leaks only. In the thesis, the combined rule is compared with a current-readings "
           "model from the same run (31.3 minutes for both), so it is as fast as current readings alone, not faster; "
           "the 38-minute figure for current readings above comes from the separate per-leak experiment. "
           "AMA ranks faults better overall but raises the alarm later on these leaks, which the combined rule fixes.")
