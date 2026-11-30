import streamlit as st
import core

st.markdown(
    "#### Fault detection when inspections measure only some sensors\n"
    "Each inspection of this metro compressor reads only one of three sensor groups. A fault that shows up in a "
    "group that was not read is invisible in the current record. This system keeps every sensor's **last earlier "
    "reading** (AMA), keeps it only while it **still carries evidence** (evidence gate), and raises alarms with a "
    "fixed **false-alarm budget** set on earlier normal data."
)

with st.container(horizontal=True):
    st.metric("Fault ranking, synthetic benchmark", "0.588", "+0.134 vs current readings", border=True, height="stretch",
              help="AI4I-PMDI, 10 schedules, PR-AUC of the evidence-gated history (0.454 with current readings only).")
    st.metric("Real compressor leaks detected", "15 of 15", "31 min mean delay", delta_color="off", delta_arrow="off", border=True,
              height="stretch", help="MetroPT-3, three leaks × five schedules, combined alarm rule, 1 false alarm per day.")
    st.metric("Real truck fleet", "+0.0034", "p = 0.001", delta_color="off", delta_arrow="off", border=True, height="stretch",
              help="SCANIA, 23,550 trucks: AMA minus current readings in PR-AUC, equal to complete data.")
    st.metric("Gap to complete data closed", "70–87%", "simulated engines", delta_color="off", delta_arrow="off", border=True,
              height="stretch", help="C-MAPSS FD001 and FD002: share of the loss from partial inspections that AMA recovers.")

st.subheader("Demo scenarios", anchor=False)
st.caption("Each button sets the machine, schedule and system clock, then opens the page that shows it.")
sc = core.scenarios()
cards = [
    ("before", ":material/schedule:", "1. Before the leak", "Normal operation 30 minutes before leak F3 is reported.",
     "app_pages/monitor.py"),
    ("alarm", ":material/error:", "2. The alarm fires", "The first alarm inside the leak, with the risk trend behind it.",
     "app_pages/monitor.py"),
    ("history", ":material/history:", "3. Why history matters", "An inspection where the pressures were not measured: "
     "current readings see nothing, history still catches the leak.", "app_pages/inspection.py"),
    ("compare", ":material/compare_arrows:", "4. Compare the alarm rules", "The whole leak replayed with three rules side "
     "by side.", "app_pages/replay.py"),
]
with st.container(horizontal=True):
    for key, icon, title, text, page in cards:
        ev, sd, clock = sc[key]
        with st.container(border=True, width=260, height="stretch"):
            st.markdown(f"{icon} **{title}**")
            st.caption(text)
            st.caption(f"{core.EVENT_NAMES[ev]}, schedule {sd + 1}, {clock:%b %d %H:%M}")
            if st.button("Open", key=f"sc_{key}", icon=":material/play_arrow:", width="stretch",
                         on_click=core.set_scenario, args=(ev, sd, clock)):
                st.switch_page(page)
    with st.container(border=True, width=260, height="stretch"):
        st.markdown(":material/fact_check: **5. Results on all datasets**")
        st.caption("What was tested in the thesis, against which baselines, and where the method does not help.")
        if st.button("Open", key="sc_results", icon=":material/play_arrow:", width="stretch"):
            st.switch_page("app_pages/validation.py")

st.subheader("How to use it", anchor=False)
st.markdown(
    "- The **sidebar** controls the whole system: test period, inspection schedule, alarm rule, alarm sensitivity and "
    "the **system clock**. Press **Play** to let the clock run like a live feed.\n"
    "- **Monitoring** shows the machine now, **Inspection check** scores one inspection with the trained models, "
    "**Alarm log** lets you acknowledge alarms and export a report, **Sensors** shows what is measured and what is "
    "carried from earlier readings.\n"
    "- At 1 false alarm per day (the default), every number equals the thesis results."
)
