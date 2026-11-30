import altair as alt
import pandas as pd
import streamlit as st

st.caption("How the method behind this system was tested in the thesis. All results use grouped cross-validation or "
           "forward-in-time splits; thresholds and settings are chosen without test data. PR-AUC: area under the "
           "precision-recall curve (1 is perfect).")

st.subheader("Main result: synthetic factory benchmark (AI4I-PMDI, 10 schedules)", anchor=False)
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
st.caption("Evidence gate minus AMA: +0.011 (95% interval +0.001 to +0.022, p = 0.045). Evidence gate minus LOCF: "
           "+0.021 (+0.007 to +0.033, p = 0.002). Paired bootstrap over machines.")

st.subheader("All datasets", anchor=False)
st.dataframe(pd.DataFrame([
    {"Dataset": "AI4I-PMDI", "Type": "synthetic factory", "Result": "Evidence gate 0.588 vs current readings 0.454 (PR-AUC)",
     "Verdict": "clear gain"},
    {"Dataset": "C-MAPSS FD001", "Type": "simulated jet engines", "Result": "AMA 0.937 vs current 0.910; complete data 0.947",
     "Verdict": "closes 70% of the gap"},
    {"Dataset": "C-MAPSS FD002", "Type": "simulated engines, 6 conditions", "Result": "AMA 0.926 vs current 0.844; complete data 0.938",
     "Verdict": "closes 87% of the gap"},
    {"Dataset": "MetroPT-3", "Type": "real metro compressor", "Result": "AMA 0.598 vs current 0.424; combined rule detects 15/15 leaks, 31 min",
     "Verdict": "gain, alarms not slower"},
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
st.caption("The Transformer is better on slowly wearing engines, where the whole history of a unit matters. On faults "
           "that appear suddenly in sensors that were not measured (AI4I-PMDI), the simple evidence-gated history is far "
           "better. FD002 Transformer: one schedule.")

st.subheader("Limits", anchor=False)
st.markdown(
    "- Most fault labels come from synthetic or simulated data; the real datasets have few recorded faults.\n"
    "- On MetroPT-3 the partial-inspection schedule is simulated on readings that were in fact complete.\n"
    "- The system has not been run live in a plant. This app replays recorded data."
)
