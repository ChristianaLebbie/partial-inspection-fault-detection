"""Condition-monitoring system for machines whose inspections measure only some sensors.

Built on the thesis "History-Informed Machine Fault Identification Under Incomplete Sensor Observations" and
replaying the real MetroPT-3 metro compressor. Run:  streamlit run demo/app.py
Data: demo_runs.parquet, demo_calib.parquet and demo_meta.json, made by build_demo_data.py with the thesis protocol.
"""
import streamlit as st
import core

st.set_page_config(page_title="Partial-inspection monitoring", page_icon=":material/sensors:", layout="wide")

page = st.navigation(
    {
        "Operations": [
            st.Page("app_pages/monitor.py", title="Monitoring", icon=":material/monitor_heart:", default=True,
                    help="Current health of the compressor at the system clock: status, risk, latest inspection and recent trend."),
            st.Page("app_pages/alarms.py", title="Alarm log", icon=":material/notifications_active:",
                    help="All alarm episodes up to the system clock, what triggered them, and a CSV export."),
            st.Page("app_pages/sensors.py", title="Sensors", icon=":material/sensors:",
                    help="Every sensor's latest reading, how old it is, and whether its history is still trusted."),
        ],
        "Analysis": [
            st.Page("app_pages/replay.py", title="Method comparison", icon=":material/compare_arrows:",
                    help="Replay the leak with current readings only, AMA and the combined rule side by side."),
            st.Page("app_pages/validation.py", title="Validation", icon=":material/fact_check:",
                    help="How the method was tested: results on five datasets from the thesis, with their limits."),
            st.Page("app_pages/about.py", title="About the system", icon=":material/info:",
                    help="How the system works, and what a production version in a plant would add."),
        ],
    },
    position="sidebar",
)

st.session_state["ctx"] = core.sidebar()
st.title(page.title, anchor=False)
page.run()
