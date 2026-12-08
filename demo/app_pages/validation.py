import altair as alt
import pandas as pd
import streamlit as st


st.subheader("RQ1: Does the existing evaluation adequately capture the diagnostic difficulties caused by incomplete inspections?", anchor=False)
st.dataframe(pd.DataFrame([
    {"Schedule (same records)": "Published AI4I-PMDI schedule", "PR-AUC, current readings": 0.878, "Hidden faults": "none"},
    {"Schedule (same records)": "Complete data", "PR-AUC, current readings": 0.778, "Hidden faults": "none"},
    {"Schedule (same records)": "Realistic schedule", "PR-AUC, current readings": 0.452, "Hidden faults": "about 1 in 5 caught"},
]), hide_index=True, alt="PR-AUC under the published schedule, complete data and a realistic schedule",
    column_config={"PR-AUC, current readings": st.column_config.NumberColumn(format="%.3f")})
st.caption("In the published file every rule-based failure sits under the inspection group that measures its causal "
           "sensors. Changing only the schedule makes the difficulty measurable; imputation and indicators stay at 0.42 to 0.45.")

st.subheader("RQ2: How much can machine history compensate for missing observations, and where do the gains come from?", anchor=False)
st.caption("AI4I-PMDI, 10 inspection schedules")
ai = pd.DataFrame({
    "Input": ["Current readings only", "LOCF with indicators", "AMA (current + last readings)", "Evidence-gated history"],
    "All faults": [0.454, 0.568, 0.577, 0.588],
    "Faults visible only in unmeasured sensors": [0.208, 0.435, 0.441, 0.451],
})
long = ai.melt("Input", var_name="Faults", value_name="PR-AUC")
st.altair_chart(alt.Chart(long).mark_bar().encode(
    y=alt.Y("Input:N", sort=list(ai.Input), title=None, axis=alt.Axis(labelLimit=260)),
    x=alt.X("PR-AUC:Q", scale=alt.Scale(domain=[0, 0.7])),
    color=alt.Color("Faults:N", legend=alt.Legend(orient="top", title=None)),
    yOffset="Faults:N", tooltip=["Input", "Faults", alt.Tooltip("PR-AUC:Q", format=".3f")]).properties(height=260),
    alt="PR-AUC of four inputs on AI4I-PMDI, for all faults and for faults visible only in unmeasured sensors")
st.caption("The gain comes from the history itself: AMA and LOCF with indicators are close (AMA − LOCF +0.008 in the "
           "main 5-schedule study, interval includes zero). The evidence gate (a further refinement under RQ3) adds a little: "
           "+0.011 over AMA (p = 0.045), +0.021 over LOCF (p = 0.002) · paired bootstrap over machines")

st.dataframe(pd.DataFrame([
    {"Hidden faults (recall at 1 false alarm per 100)": "Partly hidden (~121 per schedule)", "Current readings only": 0.324,
     "LOCF with indicators": 0.594, "AMA": 0.610},
    {"Hidden faults (recall at 1 false alarm per 100)": "Fully hidden (~97 per schedule)", "Current readings only": 0.043,
     "LOCF with indicators": 0.232, "AMA": 0.248},
]), hide_index=True, alt="Recall on partly and fully hidden faults",
    column_config={c: st.column_config.NumberColumn(format="percent") for c in
                   ["Current readings only", "LOCF with indicators", "AMA"]})

st.subheader("All datasets", anchor=False)
st.dataframe(pd.DataFrame([
    {"Dataset": "AI4I-PMDI", "Type": "synthetic factory", "Result": "AMA 0.577 vs current readings 0.454 (PR-AUC, 10 schedules); evidence gate 0.588",
     "Verdict": "clear gain"},
    {"Dataset": "C-MAPSS FD001", "Type": "simulated jet engines", "Result": "AMA 0.937 vs current 0.910; complete data 0.947",
     "Verdict": "closes 70% of the gap"},
    {"Dataset": "C-MAPSS FD002", "Type": "simulated engines, 6 conditions", "Result": "AMA 0.926 vs current 0.844; complete data 0.938",
     "Verdict": "closes 87% of the gap"},
    {"Dataset": "MetroPT-3", "Type": "real metro compressor", "Result": "Ranking: AMA 0.593 vs current 0.422 · Alarms: split rule = current only (31 min, 3 leaks × 5 schedules)",
     "Verdict": "better ranking, no faster alarms"},
    {"Dataset": "SCANIA", "Type": "real truck fleet, 23,550 trucks", "Result": "AMA minus current +0.0034 (p = 0.001), equal to complete data",
     "Verdict": "small but significant"},
    {"Dataset": "CARE wind farm A", "Type": "real wind turbines", "Result": "PR-AUC about 0.03 (chance 0.016), no method significant",
     "Verdict": "fault signal too weak for any method"},
]), hide_index=True, alt="Summary of results on the six datasets")

st.subheader("Against deep sequence models", anchor=False)
st.dataframe(pd.DataFrame([
    {"Model": "AMA + XGBoost", "AI4I-PMDI": 0.584, "C-MAPSS FD001": 0.937, "C-MAPSS FD002": 0.926},
    {"Model": "Evidence-gated history + XGBoost", "AI4I-PMDI": 0.588, "C-MAPSS FD001": 0.937, "C-MAPSS FD002": 0.926},
    {"Model": "GRU-D (tuned)", "AI4I-PMDI": 0.386, "C-MAPSS FD001": None, "C-MAPSS FD002": None},
    {"Model": "Causal Transformer (tuned)", "AI4I-PMDI": 0.222, "C-MAPSS FD001": 0.975, "C-MAPSS FD002": 0.962},
]), hide_index=True, alt="PR-AUC of history inputs and tuned sequence models",
    column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["AI4I-PMDI", "C-MAPSS FD001", "C-MAPSS FD002"]})
