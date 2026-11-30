import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; info = ctx["info"]; tr = info["train"]
st.caption(f"Models for {core.EVENT_NAMES[ctx['event']]}, schedule {ctx['seed'] + 1}. A separate set is trained for "
           "each test period, always on data recorded before it.")

with st.container(horizontal=True):
    st.metric("Training period", f"{pd.Timestamp(tr['fit_from']):%b %d} – {pd.Timestamp(tr['fit_to']):%b %d}",
              border=True, height="stretch")
    st.metric("Training inspections", f"{tr['n_fit']:,}", border=True, height="stretch")
    st.metric("Of which during earlier leaks", f"{tr['n_fit_leak']:,}", border=True, height="stretch")
    st.metric("Calibration inspections (normal)", f"{tr['n_cal']:,}", border=True, height="stretch",
              help=f"{pd.Timestamp(tr['cal_from']):%b %d} – {pd.Timestamp(tr['cal_to']):%b %d}: the most recent 20% of "
                   "the normal training windows, held out to set the alarm thresholds.")

st.subheader("Models", anchor=False)
tc, th = info["thr"]["combined"]
fmt = lambda v: "never alarms" if np.isposinf(v) else f"{v:.4f}"
st.dataframe(pd.DataFrame([
    {"Model": "Current readings only", "Inputs": f"{len(tr['features_current'])} sensors as measured now",
     "Alarm threshold": fmt(info["thr"]["current"]), "Used by": "Current readings rule"},
    {"Model": "AMA", "Inputs": f"{len(tr['features_ama'])}: readings now + last earlier reading of each sensor",
     "Alarm threshold": fmt(info["thr"]["ama"]), "Used by": "AMA rule"},
    {"Model": "Combined rule, current part", "Inputs": f"{len(tr['features_current'])} sensors as measured now",
     "Alarm threshold": fmt(tc), "Used by": "Combined rule"},
    {"Model": "Combined rule, history part", "Inputs": f"{len(tr['features_ama'])}, trained with onset examples",
     "Alarm threshold": fmt(th), "Used by": "Combined rule"},
]), hide_index=True, alt="The models, their inputs and alarm thresholds")
st.caption(f"All models: gradient-boosted trees (XGBoost, 300 trees, depth 4, learning rate 0.05). Thresholds for "
           f"{ctx['fa']:g} false alarm(s) per day on the calibration inspections. Combined rule: "
           f"{info['share']:.0%} of the false-alarm budget to the current part, chosen on the previous leak.")

st.subheader("Evidence gate", anchor=False)
ev = pd.DataFrame([{"Sensor": core.nice(s), "Group": core.sensor_group(s), "Evidence kept": v["E"]}
                   for s, v in info["evidence"].items() if v["E"] == v["E"]])
ev["Evidence kept"] = ev["Evidence kept"].clip(upper=1.2)
rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color="#d62728").encode(x="x:Q")
bars = alt.Chart(ev).mark_bar().encode(
    x=alt.X("Evidence kept:Q", scale=alt.Scale(domain=[0, 1.2]), title="Evidence kept by the last reading (E)"),
    y=alt.Y("Sensor:N", sort="-x", title=None), color=alt.Color("Group:N", legend=alt.Legend(orient="top", title=None)),
    tooltip=["Sensor", "Group", alt.Tooltip("Evidence kept:Q", format=".2f")])
st.altair_chart((bars + rule).properties(height=22 * len(ev) + 40),
                alt="Evidence kept by each sensor's last reading, with the gate at 0.5")
st.caption("E = how well the last earlier reading separates faults from normal operation, divided by how well the "
           "current reading does, on training data only. History is kept when E ≥ 0.5 (red line). On this slowly "
           "changing compressor every sensor keeps its evidence; on AI4I-PMDI the gate drops speed and torque history.")

st.subheader("Safeguards against leakage", anchor=False)
st.markdown(
    "- Training, calibration and threshold choice use only data recorded **before** the test period.\n"
    "- History features use strictly earlier inspections; a unit test checks that changing present or future data "
    "never changes a record's features.\n"
    "- Labels are never an input. The maintenance record is shown only to evaluate the alarms."
)
