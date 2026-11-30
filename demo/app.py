"""Condition-monitoring system for machines whose inspections measure only some sensors.

Built on the thesis "History-Informed Machine Fault Identification Under Incomplete Sensor Observations" and
replaying the real MetroPT-3 metro compressor. Run:  streamlit run demo/app.py
Data and models: demo_runs.parquet, demo_calib.parquet, demo_meta.json and models/, made by build_demo_data.py
with the thesis protocol.
"""
import streamlit as st
import core

st.set_page_config(page_title="Partial-inspection monitoring", page_icon=":material/sensors:", layout="wide")

page = st.navigation(
    {
        "": [
            st.Page("app_pages/home.py", title="Start here", icon=":material/home:", default=True,
                    help="What the system does in one minute, the key results, and one-click demo scenarios."),
        ],
        "Operations": [
            st.Page("app_pages/monitor.py", title="Monitoring", icon=":material/monitor_heart:",
                    help="Current health of the compressor at the system clock: status, risk, latest inspection and trend."),
            st.Page("app_pages/inspection.py", title="Inspection check", icon=":material/troubleshoot:",
                    help="Score one inspection with the trained models and see what changes when a sensor group is not measured."),
            st.Page("app_pages/alarms.py", title="Alarm log", icon=":material/notifications_active:",
                    help="Alarm episodes up to the system clock: acknowledge them, add notes, export a report."),
            st.Page("app_pages/sensors.py", title="Sensors", icon=":material/sensors:",
                    help="Every sensor's latest reading, how old it is, and whether its history is still trusted."),
        ],
        "Analysis": [
            st.Page("app_pages/replay.py", title="Method comparison", icon=":material/compare_arrows:",
                    help="Replay the leak with current readings only, AMA and the combined rule side by side."),
            st.Page("app_pages/model.py", title="Model card", icon=":material/model_training:",
                    help="What the models were trained on, their inputs, thresholds and the evidence gate."),
            st.Page("app_pages/validation.py", title="Validation", icon=":material/fact_check:",
                    help="How the method was tested: results on six datasets from the thesis, with their limits."),
            st.Page("app_pages/about.py", title="About the system", icon=":material/info:",
                    help="How the system works, and what a production version in a plant would add."),
        ],
    },
    position="sidebar",
)

ctx = core.sidebar()
st.session_state["ctx"] = ctx
core.player(ctx)
st.title(page.title, anchor=False)
page.run()
