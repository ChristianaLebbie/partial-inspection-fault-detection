import numpy as np
import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; d, info, clock = ctx["d"], ctx["info"], ctx["clock"]
now = d[d.time <= clock]
if now.empty:
    st.info("Waiting for the first inspection.", icon=":material/schedule:")
    st.stop()
row = now.iloc[-1]
actual = [g for g in core.groups() if g in row.measured]
st.badge(f"Inspection {row.time:%b %d, %H:%M} · record: {'air leak' if row.leak else 'normal'}", icon=":material/event:", color="red" if row.leak else "gray")

with st.container(border=True):
    chosen = st.pills("Sensor groups measured in this inspection", list(core.groups()), default=actual,
                      selection_mode="multi", key=f"insp_{ctx['event']}_{ctx['seed']}_{row.time:%Y%m%d%H%M}",
                      help="The actual inspection is preselected. Change it to see what each method does when a "
                           "group is or is not measured. The last earlier readings stay what they were.")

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
        st.success("Detected only through the last readings of unmeasured sensors.", icon=":material/lightbulb:", title="History catches the leak")
        if not res["combined"]["alarm"]:
            st.caption(f"Combined rule: {info['share']:.0%} of the alarm budget on current readings for this leak.")
    elif not res["ama"]["alarm"] and not res["current"]["alarm"]:
        st.info("No alarm on this inspection.", icon=":material/info:")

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
