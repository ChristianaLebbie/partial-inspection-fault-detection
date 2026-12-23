"""Condition-monitoring system for machines whose inspections measure only some sensors.

Built on the thesis "History-Informed Machine Fault Identification Under Incomplete Sensor Observations" and
replaying the real MetroPT-3 metro compressor. Run:  streamlit run demo/app.py
Data and models: demo_runs.parquet, demo_calib.parquet, demo_meta.json and models/, made by build_demo_data.py
with the thesis protocol.
"""

import core
import streamlit as st

st.set_page_config(
    page_title="APU-01 · Condition monitoring",
    page_icon=":material/sensors:",
    layout="wide",
)

page = st.navigation(
    {
        "Operations": [
            st.Page(
                "app_pages/monitor.py",
                title="Dashboard",
                icon=":material/dashboard:",
                default=True,
                help="Machine status, risk trend, recent alarms and sensor groups at the system clock.",
            ),
            st.Page(
                "app_pages/inspection.py",
                title="Inspection check",
                icon=":material/troubleshoot:",
                help="Score one inspection with the trained models; switch sensor groups on or off.",
            ),
            st.Page(
                "app_pages/alarms.py",
                title="Alarm log",
                icon=":material/notifications_active:",
                help="Alarm episodes: acknowledge, add notes, export CSV or report.",
            ),
            st.Page(
                "app_pages/sensors.py",
                title="Sensors",
                icon=":material/sensors:",
                help="Each sensor's value, whether measured now or from history, its age and evidence kept.",
            ),
        ],
        "Analysis": [
            st.Page(
                "app_pages/replay.py",
                title="Method comparison",
                icon=":material/compare_arrows:",
                help="Current readings only, AMA and the combined rule replayed side by side.",
            ),
            st.Page(
                "app_pages/validation.py",
                title="Performance",
                icon=":material/insights:",
                help="Results on all datasets and against deep sequence models.",
            ),
        ],
        "System": [
            st.Page(
                "app_pages/model.py",
                title="Model card",
                icon=":material/model_training:",
                help="Training and calibration data, inputs, thresholds, evidence gate.",
            ),
        ],
    },
    position="sidebar",
)

ctx = core.sidebar()
st.session_state["ctx"] = ctx
core.player(ctx)
if page.title != "Dashboard":
    st.title(page.title, anchor=False)
page.run()
