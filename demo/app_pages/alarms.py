import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; d, info, clock, m = ctx["d"], ctx["info"], ctx["clock"], ctx["method"]
st.caption(f"{core.METHODS[m]} · {ctx['fa']:g} false alarm(s) per day allowed · up to {clock:%b %d %Y, %H:%M}")

ep = core.episodes(d, m, until=clock)
delay, fa = core.detection(d, info, m, until=clock)
acks = st.session_state.setdefault("acks", {})          # acknowledgements and notes, kept for this browser session
prefix = f"{ctx['event']}|{ctx['seed']}|{m}|{ctx['fa']}|"

with st.container(horizontal=True):
    st.metric("Alarm episodes", len(ep), border=True, height="stretch")
    st.metric("Open (not acknowledged)", sum(1 for s in ep.start if not acks.get(prefix + str(s), {}).get("ack")),
              border=True, height="stretch")
    st.metric("Matching the maintenance record", int(ep.leak.sum()) if len(ep) else 0, border=True, height="stretch")
    st.metric("False alarm inspections", fa, border=True, height="stretch",
              help="Alarming inspections on windows that the maintenance record marks as normal.")
    st.metric("Leak first detected", "not yet" if delay is None else f"after {delay:.0f} min", border=True, height="stretch",
              help="Minutes from the reported leak start to the end of the first alarming inspection inside the leak.")

if ep.empty:
    st.info("No alarms up to the system clock.", icon=":material/notifications_off:")
    st.stop()

tab = pd.DataFrame({
    "key": [prefix + str(s) for s in ep.start],
    "Start": ep.start, "End": ep.end,
    "Duration (min)": ((ep.end - ep.start).dt.total_seconds() / 60).round().astype(int),
    "Inspections": ep.n, "Peak risk": ep.peak.round(2),
    "Triggered by": ["both models" if c and h else "current-readings model" if c else "history model" if h
                     else core.METHODS[m] for c, h in zip(ep.cur, ep.his)],
    "Maintenance record": ["air leak" if x else "normal operation" for x in ep.leak],
}).sort_values("Start", ascending=False).reset_index(drop=True)
tab["Acknowledged"] = [acks.get(k, {}).get("ack", False) for k in tab.key]
tab["Note"] = [acks.get(k, {}).get("note", "") for k in tab.key]
if m != "combined":
    tab = tab.drop(columns="Triggered by")

edited = st.data_editor(
    tab, hide_index=True, key=f"ack_editor_{prefix}", alt="Alarm episodes with acknowledgement and notes",
    disabled=[c for c in tab.columns if c not in ("Acknowledged", "Note")],
    column_config={"key": None,
                   "Start": st.column_config.DatetimeColumn(format="MMM D, HH:mm"),
                   "End": st.column_config.DatetimeColumn(format="MMM D, HH:mm"),
                   "Peak risk": st.column_config.NumberColumn(format="%.2f"),
                   "Acknowledged": st.column_config.CheckboxColumn(help="Tick when an operator has seen the alarm."),
                   "Note": st.column_config.TextColumn(help="What was checked or found, e.g. the technician's finding.")})
for _, r in edited.iterrows():
    acks[r.key] = dict(ack=bool(r.Acknowledged), note=str(r.Note or ""))
st.caption("An episode joins alarming inspections less than 30 minutes apart. Acknowledgements and notes are kept "
           "while this browser tab is open. The maintenance-record column is for evaluation; in a plant it would be "
           "filled in after the technician's check.")

out = edited.drop(columns="key")
report = "\n".join([
    "# Alarm report: metro train air compressor (MetroPT-3)",
    "",
    f"- Test period: {core.EVENT_NAMES[ctx['event']]}, inspection schedule {ctx['seed'] + 1}",
    f"- Alarm rule: {core.METHODS[m]}; sensitivity {ctx['fa']:g} false alarm(s) per day (set on earlier normal data)",
    f"- Report up to: {clock:%Y-%m-%d %H:%M}",
    f"- Reported leak: {info['leak'][0]:%Y-%m-%d %H:%M} to {info['leak'][1]:%Y-%m-%d %H:%M}",
    f"- Leak first detected: {'not yet' if delay is None else f'{delay:.0f} minutes after the reported start'}",
    f"- Alarm episodes: {len(out)}, of which matching the maintenance record: {int((out['Maintenance record'] == 'air leak').sum())}",
    f"- False alarm inspections: {fa}",
    "",
    "| " + " | ".join(out.columns) + " |",
    "|" + "---|" * len(out.columns),
    *["| " + " | ".join(f"{v:%Y-%m-%d %H:%M}" if isinstance(v, pd.Timestamp) else str(v) for v in r) + " |"
      for r in out.itertuples(index=False)],
    "",
    "Replay of recorded data; models trained only on data from before the test period.",
])
with st.container(horizontal=True):
    st.download_button("Download alarm log (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name=f"alarm_log_{ctx['event']}_schedule{ctx['seed'] + 1}.csv", mime="text/csv",
                       icon=":material/table:")
    st.download_button("Download alarm report (Markdown)", report.encode("utf-8"),
                       file_name=f"alarm_report_{ctx['event']}_schedule{ctx['seed'] + 1}.md", mime="text/markdown",
                       icon=":material/description:")
