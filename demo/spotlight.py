"""Single-record counterfactual using the original fitted MetroPT-3 models."""
import streamlit as st
import core

OPTIONS = ["Original inspection", "Add pressures", "Read all groups"]

@st.dialog("Alarm thresholds", width="large")
def explain(results, mode):
    st.write("The recorded leak stays the same. Only the sensor groups available at this inspection change. Each model uses its own threshold calibrated on earlier data.")
    st.table([{"Rule": name, "Score": f"{r['score']:.6f}", "Threshold": f"{r['threshold']:.6f}",
               "Decision": "Alarm" if r["alarm"] else "No alarm"}
              for name, r in results.items()])
    st.caption("Scores are compared within rows. The split rule uses a ratio, so its score can exceed one. These values are not percentages.")
    st.markdown("**Model design** A past reading can help one inspection and hurt another. Chapter 6 trains a combiner on predictions for machines excluded from each training fold. Open Engine tests to judge that method across machines.")
    st.caption("This case was selected to show disagreement. The replay uses a split alarm budget. It illustrates the motivation for the separate stacking experiment.")

def show():
    event, seed, time = core.scenarios()["history"]
    data, info = core.run(event, seed, 1.0)
    row = data[data.time == time].iloc[0]
    original = [g for g in core.groups() if g in row.measured]
    with st.container(border=True):
        st.badge("Recorded air leak", color="red", icon=":material/air:")
        st.markdown("### Sensor coverage · Fixed inspection")
        st.caption(f"MetroPT-3  /  {event}  /  {time:%d %b %Y · %H:%M}  /  Schedule {seed+1}  ·  One fixed inspection, separate from the playback clock")
        mode = st.segmented_control("Sensor availability", OPTIONS, default=OPTIONS[0],
                                    key="evidence_mode", width="stretch", label_visibility="collapsed") or OPTIONS[0]
        groups = [original, original + ["Pressures"], list(core.groups())][OPTIONS.index(mode)]
        st.caption("Measured now   ·   " + "   +   ".join(groups))
        raw = core.score_inspection(event, seed, row, groups, info)
        results = {label:raw[key] for label,key in zip(["Current only", "Current + history (AMA)", "Split alarm rule"], ["current","ama","combined"])}
        for col,(name,r) in zip(st.columns(3),results.items()):
            hit = r["alarm"]
            ink,bg = ("#07594c","#d9f6ec") if hit else ("#803815","#fff0df")
            col.html(f'<div style="background:{bg};color:{ink};border-radius:12px;padding:14px 18px;border-left:5px solid {ink}"><div style="font-size:14px">{name}</div><strong style="font-size:23px">{"Leak detected" if hit else "Leak missed"}</strong><div style="font-size:13px">Score {r["score"]:.5f} &nbsp; {"&gt;" if hit else "≤"} &nbsp; {r["threshold"]:.5f} threshold</div></div>')
        if st.button("Score details", icon=":material/lightbulb:", key="explain_replay"):
            explain(results, mode)
    with st.expander("Independent system test"):
        st.write("Check whether the alarm decisions respond to sensor availability. Keep the leak and inspection time fixed. Select each sensor setting above and record the three decisions in order.")
        log = st.session_state.setdefault("case_log", {})
        choices = ["Detected", "Missed"]
        with st.form("record_" + mode):
            st.markdown(f"**{mode}**")
            observed = [col.radio(name, choices, index=None, key=mode+name) for col,name in zip(st.columns(3),results)]
            if st.form_submit_button("Record observation"):
                if None in observed:
                    st.warning("Select a decision for each rule.")
                else:
                    expected = dict(zip(OPTIONS, [(False, True, False), (True, True, True), (True, False, True)]))[mode]
                    log[mode] = [{"Setting":mode, "Rule":name, "Observed":answer,
                                  "Expected":choices[int(not target)],
                                  "Result":"Pass" if answer == choices[int(not target)] and bool(r["alarm"]) == target else "Check"}
                                 for (name,r),answer,target in zip(results.items(), observed, expected)]
        st.progress(len(log)/3, text=f"{len(log)} of 3 settings recorded")
        if log:
            import pandas as pd
            report = pd.DataFrame([row for key in OPTIONS for row in log.get(key, [])])
            st.dataframe(report, hide_index=True, width="stretch")
            st.download_button("Download test record", report.to_csv(index=False), "APU01_F3_test.csv", "text/csv")
            st.caption("Download before closing the session. Results stay in this browser session. Pass means the display matches the reference decision, including any expected miss.")

