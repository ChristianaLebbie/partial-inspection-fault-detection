import numpy as np
import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; d, info, clock = ctx["d"], ctx["info"], ctx["clock"]
now = d[d.time <= clock]
if now.empty:
    st.info("No inspections yet at this time. Move the system clock forward.", icon=":material/schedule:")
    st.stop()
row = now.iloc[-1]
actual = [g for g in core.groups() if g in row.measured]
st.caption(f"Inspection of {row.time:%b %d %Y, %H:%M}, scored by the models trained on data up to "
           f"{pd.Timestamp(info['train']['fit_to']):%b %d}. Maintenance record at this time: "
           f"**{'air leak' if row.leak else 'normal operation'}**.")

with st.container(border=True):
    chosen = st.pills("Sensor groups measured in this inspection", list(core.groups()), default=actual,
                      selection_mode="multi", key=f"insp_{ctx['event']}_{ctx['seed']}_{row.time:%Y%m%d%H%M}",
                      help="The actual inspection is preselected. Change it to see what each method does when a "
                           "group is or is not measured. The last earlier readings stay what they were.")
    st.caption(f"Actually measured: {', '.join(actual) or 'none'}. Readings for a group you add come from the "
               "recorded data at this time.")

res = core.score_inspection(ctx["event"], ctx["seed"], row, chosen or [], info)
cols = st.columns(3)
for col, m in zip(cols, ["current", "ama", "combined"]):
    r = res[m]
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{core.METHODS[m]}**")
        if m == "combined":
            st.metric("Risk index", f"{r['score']:.2f}", help="Highest of the two models' scores divided by their thresholds.")
        else:
            st.metric("Fault score", f"{r['score']:.3f}", help=f"Alarm threshold {r['threshold']:.3f} "
                                                              f"({ctx['fa']:g} false alarm(s) per day).")
        if r["alarm"]:
            st.badge("Alarm", icon=":material/error:", color="red")
        else:
            st.badge("No alarm", icon=":material/check_circle:", color="green")

if row.leak:
    if res["ama"]["alarm"] and not res["current"]["alarm"]:
        st.success("The leak is caught only because the system remembers the last readings of the sensors that were "
                   "not measured now. This is the case the thesis is about.", icon=":material/lightbulb:",
                   title="History catches what the current record misses")
        if not res["combined"]["alarm"]:
            st.caption(f"The combined rule does not alarm here: on this compressor it gives "
                       f"{info['share']:.0%} of its false-alarm budget to the current-readings model (chosen on the "
                       "previous leak), so it relies on the inspections where the pressures are measured. This is "
                       "why it is never slower than current readings, but here it does not gain from history either.")
    elif not res["ama"]["alarm"] and not res["current"]["alarm"]:
        st.info("Neither model alarms on this single inspection. Try adding the Pressures group, or move the clock.",
                icon=":material/info:")

st.subheader("Inputs the models see", anchor=False)
meas = {s for g in (chosen or []) for s in core.groups()[g]}
rows = []
for s in core.sensors():
    rows.append({"Sensor": core.nice(s), "Group": core.sensor_group(s),
                 "Current readings only": row[f"true_{s}"] if s in meas else None,
                 "AMA: reading now": row[f"true_{s}"] if s in meas else None,
                 "AMA: last earlier reading": row[f"last_{s}"],
                 "Age (inspections)": None if np.isnan(row[f"stale_{s}"]) else int(row[f"stale_{s}"])})
st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Model inputs for this inspection, sensor by sensor",
             column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                            ["Current readings only", "AMA: reading now", "AMA: last earlier reading"]})
st.caption("Empty cells are unmeasured. The current-readings model sees only the first value column; AMA also sees "
           "every sensor's last earlier reading. On this compressor all sensors' histories pass the evidence gate.")
