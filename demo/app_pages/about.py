import streamlit as st

st.caption("A condition-monitoring system for machines whose inspections measure only some of their sensors.")

st.subheader("The problem", anchor=False)
st.markdown(
    "In many plants a machine is not measured completely every time. An inspection round reads one group of sensors, "
    "the next round another. A fault that shows up only in a sensor that was not read is invisible in the current "
    "record, so a model that looks only at the current record misses it."
)

st.subheader("How the system works", anchor=False)
with st.container(horizontal=True):
    for icon, title, text in [
        (":material/sensors:", "1. Inspection", "A new inspection arrives with the sensors measured this time."),
        (":material/history:", "2. History", "Each unmeasured sensor's last earlier reading and its age are added (AMA)."),
        (":material/filter_alt:", "3. Evidence gate", "A sensor's history is kept only if it still carries at least half of its fault evidence."),
        (":material/model_training:", "4. Fault score", "A gradient-boosted model scores the inspection."),
        (":material/notifications_active:", "5. Alarm", "Two models share a false-alarm budget set on earlier normal data."),
    ]:
        with st.container(border=True, width=210, height="stretch"):
            st.markdown(f"{icon} **{title}**")
            st.caption(text)

st.subheader("What a plant deployment would add", anchor=False)
st.markdown(
    "This app replays recorded data. To run it on a real machine, a production version would also need:\n\n"
    "- **Data connection** to the plant's data system (SCADA or historian), so each inspection is scored as it arrives.\n"
    "- **Work orders**: alarms sent to the maintenance system (CMMS), with the technician's finding fed back as a label.\n"
    "- **Retraining and recalibration** on a schedule, and whenever the inspection routine changes.\n"
    "- **Alarm handling**: acknowledgement, notes, escalation, and an audit log of who saw what and when.\n"
    "- **Several machines** in one view, with user accounts and roles.\n"
    "- **Monitoring of the model itself**, for example drift in the sensor data or in the false-alarm rate."
)

st.subheader("Source", anchor=False)
st.markdown(
    "Master's thesis *History-Informed Machine Fault Identification Under Incomplete Sensor Observations*, "
    "Christiana Lebbie, Huazhong University of Science and Technology (supervisor Assoc. Prof. Jing Xu). "
    "Code and results: [GitHub](https://github.com/ChristianaLebbie/partial-inspection-fault-detection). "
    "Data: MetroPT-3, Davari et al. (2021), UCI Machine Learning Repository, CC BY 4.0."
)
