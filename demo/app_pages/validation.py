import altair as alt
import pandas as pd
import streamlit as st


st.subheader("AI4I-PMDI · 10 inspection schedules", anchor=False)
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
st.caption("Gate − AMA +0.011 (p = 0.045) · Gate − LOCF +0.021 (p = 0.002) · paired bootstrap over machines")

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
     "Verdict": "too few faults to tell"},
]), hide_index=True, alt="Summary of results on the six datasets")

st.subheader("Against deep sequence models", anchor=False)
st.dataframe(pd.DataFrame([
    {"Model": "Evidence-gated history + XGBoost", "AI4I-PMDI": 0.588, "C-MAPSS FD001": 0.937, "C-MAPSS FD002": 0.926},
    {"Model": "GRU-D (tuned)", "AI4I-PMDI": 0.386, "C-MAPSS FD001": None, "C-MAPSS FD002": None},
    {"Model": "Causal Transformer (tuned)", "AI4I-PMDI": 0.222, "C-MAPSS FD001": 0.975, "C-MAPSS FD002": 0.962},
]), hide_index=True, alt="PR-AUC of the evidence gate and tuned sequence models",
    column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["AI4I-PMDI", "C-MAPSS FD001", "C-MAPSS FD002"]})
