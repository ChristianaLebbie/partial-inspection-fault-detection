import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; info = ctx["info"]; tr = info["train"]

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
st.caption(f"XGBoost · 300 trees · depth 4 · learning rate 0.05 · {ctx['fa']:g} false alarm/day · combined-rule share {info['share']:.0%}")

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
st.caption("History kept when E ≥ 0.5 (training data only).")

st.subheader("Safeguards against leakage", anchor=False)
with st.container(horizontal=True):
    st.badge("Trained only on data before the test period", icon=":material/history:", color="green")
    st.badge("History from strictly earlier inspections", icon=":material/lock_clock:", color="green")
    st.badge("Thresholds set on earlier normal data", icon=":material/tune:", color="green")
    st.badge("Labels never used as input", icon=":material/block:", color="green")
