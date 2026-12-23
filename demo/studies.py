"""Published-in-app summaries of fixed thesis comparisons, separate from replay controls."""
import streamlit as st
from pathlib import Path
import pandas as pd


def engine_results():
    st.subheader("Does learning the combination help?", anchor=False)
    left, right = st.columns(2)
    dataset = left.radio("Held-out engines", ["FD003", "FD004"], horizontal=True)
    seed = right.selectbox("Inspection schedule", ["Mean of three", "Seed 0", "Seed 1", "Seed 2"])
    path = Path(__file__).resolve().parents[1] / "results" / f"exp52_{dataset.lower()}.csv"
    data = pd.read_csv(path)
    if seed != "Mean of three":
        data = data[data.seed == int(seed[-1])]
    methods = {"SELECT":"Selected stack", "expert_C":"Current readings", "expert_H":"Gated history",
               "expert_S":"Fixed GRU", "AVG_CHS":"Equal average", "STACK_CHS":"Plain stack",
               "IA_CHS":"Three experts + inspection terms", "IA_CH":"Two experts + inspection terms"}
    scores = data.groupby("method")[["PR_AUC", "recall_all", "FA_realised_per100"]].mean().loc[list(methods)]
    diff = scores.loc["SELECT", "PR_AUC"] - scores.loc["STACK_CHS", "PR_AUC"]
    st.write(f"Selected stack minus plain stack **{diff:+.4f} PR-AUC**. Compare recall alongside realised false alarms at the same training target.")
    scores.index = scores.index.map(methods)
    scores.index.name = "Method"
    scores.columns = ["PR-AUC", "Recall", "False alarms per 100 normal records"]
    st.dataframe(scores, width="stretch", height="content",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in scores})
    st.caption("Experiment 52 · Five outer folds grouped by engine. The selection step can change the number of experts. Compare the three-expert model with inspection terms against the plain stack to isolate those terms.")
    st.download_button("Download displayed scores", scores.to_csv(), f"{dataset}_comparison.csv", "text/csv")

STUDIES = {
    "Hidden faults": (
        "AI4I-PMDI · Chapter 4", "Recall", 100,
        [("Hidden", "19.9", "44.9"), ("Fully hidden", "4.3", "24.8"), ("Visible", "81", "68")],
        "Current only", "Current + last readings (AMA)",
        "History recovered hidden faults but reduced recall when the sensors revealing a fault were already visible.",
        "Target of one false alarm per 100 normal records. Visible recall is rounded. Fully hidden faults are a subset of hidden faults."),
    "Engine tests": (
        "C-MAPSS · Experiment 52", "PR-AUC", 1,
        [("FD003", "0.9339", "0.9651"), ("FD004", "0.9160", "0.9542")],
        "AMA", "Selected stack",
        "The learned combination outranked AMA on both held-out subsets. Neither comparison established superiority over the fixed GRU.",
        "Three schedules per subset. Gains over AMA were 0.0312 and 0.0382, both with Holm-adjusted p = 0.004. Original estimates before the inner-fold audit."),
    "Truck fleet": (
        "SCANIA · Experiment 56", "PR-AUC", 0.06,
        [("23,550 trucks", "0.0420", "0.0508")],
        "Validation-selected GRU", "Two-expert stack",
        "The stack improved ranking over the tuned GRU. The gain over carry-forward with indicators was inconclusive.",
        "Paired gain over the GRU +0.0088, 95% interval +0.0056 to +0.0118. Full fleet, separate from the 2,121-truck audit sample."),
    "Compressor": (
        "MetroPT-3 · Three leaks", "PR-AUC", 1,
        [("Air leaks", "0.422", "0.593")],
        "Current only", "AMA",
        "History improved ranking. The split alarm rule and current-only rule had the same reported delay of 31 minutes.",
        "Three leak periods and five schedules. The replay below lets you inspect a single decision at a time."),
}

def overview():
    st.html("""
    <style>
    .pfi-hero{background:linear-gradient(115deg,#102741,#12475b);color:white;border-radius:16px;padding:23px 28px}
    .pfi-hero small{color:#90efdb;letter-spacing:2px;font-weight:700}
    .pfi-hero h1{color:white!important;font-size:clamp(25px,3vw,38px);line-height:1.14;padding:10px 0}
    .pfi-hero p{color:#e0edf6;margin:0;max-width:85ch}
    .pfi-chart{display:grid;grid-template-columns:minmax(72px,1fr) 3fr;gap:13px;align-items:center;font-size:14px}
    .pfi-line{display:grid;grid-template-columns:1fr 62px;gap:6px;align-items:center;font-variant-numeric:tabular-nums}
    .pfi-track{background:#8cabc42b;border-radius:4px}
    .pfi-track i{display:block;height:11px;border-radius:4px}
    </style>
    <div class="pfi-hero"><small>FAULT IDENTIFICATION &nbsp; / &nbsp; PARTIAL INSPECTIONS</small>
    <h1>When should we trust sensor history?</h1>
    <p>Inspections leave gaps. A previous reading can reveal a hidden fault or obscure new evidence. Explore the studies, then replay an air leak on a metro compressor.</p></div>""")
    st.space("small")
    key = st.segmented_control("Explore the evidence", list(STUDIES), default="Hidden faults",
                               selection_mode="single", width="stretch", key="study_view") or "Hidden faults"
    source, metric, scale, rows, first, second, result, note = STUDIES[key]
    with st.container(border=True):
        graph, story = st.columns([1.45, 1], gap="large")
        graph.markdown(f"**{source}**")
        graph.caption(f"{metric} · 0 to {scale:g}" + ("% " if scale == 100 else " ") + "· Higher is better")
        colors = ("#6996d3", "#13a08b")
        legend = " &nbsp; ".join(f'<span style="color:{c}">●</span> {label}' for c,label in zip(colors,(first,second)))
        bars = ""
        for label,a,b in rows:
            bars += f"<b>{label}</b><div>"
            for color,value,method in zip(colors,(a,b),(first,second)):
                v = value + ("%" if scale == 100 else "")
                bars += f'<div class="pfi-line" aria-label="{method} {v}"><div class="pfi-track"><i style="width:{float(value)*100/scale}%;background:{color}"></i></div><strong>{v}</strong></div>'
            bars += "</div>"
        graph.html(f'<div style="font-size:14px;margin-bottom:12px">{legend}</div><div class="pfi-chart">{bars}</div>')
        story.markdown("**What changes?**")
        story.write(result)
        story.caption(note)
    if key == "Engine tests":
        engine_results()
    with st.expander("How the thesis combines current and historical evidence"):
        st.write("A current-reading model protects fresh evidence. A second model uses previous readings from sensors selected on training data. A third expert can model sequences with a GRU. A logistic model learns to combine scores computed for machines held out of each training fold.")
        st.write("The inner folds select two or three experts. Outer test machines assess ranking by area under the precision–recall curve (PR-AUC). Adding inspection terms showed no consistent gain. Isolating the history gate still requires a matched comparison.")
        st.caption("Study figures stay fixed when you change the replay. The MetroPT-3 replay divides an alarm budget between two rules. The learned stack is evaluated separately.")

