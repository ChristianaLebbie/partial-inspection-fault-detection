import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; d, info, clock, m = ctx["d"], ctx["info"], ctx["clock"], ctx["method"]
st.caption(f"{core.METHODS[m]} · {ctx['fa']:g} false alarm(s) per day allowed · up to {clock:%b %d %Y, %H:%M}")

ep = core.episodes(d, m, until=clock)
delay, fa = core.detection(d, info, m, until=clock)
hours = max((clock - d.time.min()).total_seconds() / 3600, 1e-9)

with st.container(horizontal=True):
    st.metric("Alarm episodes", len(ep), border=True, height="stretch")
    st.metric("Matching the maintenance record", int(ep.leak.sum()) if len(ep) else 0, border=True, height="stretch")
    st.metric("False alarm inspections", fa, border=True, height="stretch",
              help="Alarming inspections on windows that the maintenance record marks as normal.")
    st.metric("Leak first detected", "not yet" if delay is None else f"after {delay:.0f} min", border=True, height="stretch",
              help="Minutes from the reported leak start to the end of the first alarming inspection inside the leak.")

if ep.empty:
    st.info("No alarms up to the system clock.", icon=":material/notifications_off:")
    st.stop()

tab = pd.DataFrame({
    "Start": ep.start, "End": ep.end,
    "Duration (min)": ((ep.end - ep.start).dt.total_seconds() / 60).round().astype(int),
    "Alarming inspections": ep.n,
    "Peak risk": ep.peak.round(2),
    "Triggered by": ["current-readings model and history model" if c and h else "current-readings model" if c
                     else "history model" if h else core.METHODS[m] for c, h in zip(ep.cur, ep.his)],
    "Maintenance record": ["air leak" if x else "normal operation" for x in ep.leak],
}).sort_values("Start", ascending=False)
if m != "combined":
    tab = tab.drop(columns="Triggered by")

st.dataframe(tab, hide_index=True, alt="Alarm episodes up to the system clock",
             column_config={"Start": st.column_config.DatetimeColumn(format="MMM D, HH:mm"),
                            "End": st.column_config.DatetimeColumn(format="MMM D, HH:mm"),
                            "Peak risk": st.column_config.NumberColumn(format="%.2f")})
st.caption("An episode joins alarming inspections less than 30 minutes apart. The maintenance-record column is "
           "for evaluation; in a plant it would be filled in after the technician's check.")
st.download_button("Download alarm log (CSV)", tab.to_csv(index=False).encode("utf-8"),
                   file_name=f"alarm_log_{ctx['event']}_schedule{ctx['seed'] + 1}.csv", mime="text/csv",
                   icon=":material/download:")
