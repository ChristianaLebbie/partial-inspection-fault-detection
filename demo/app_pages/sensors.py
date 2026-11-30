import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import core

ctx = st.session_state["ctx"]; d, info, clock = ctx["d"], ctx["info"], ctx["clock"]
now = d[d.time <= clock]
if now.empty:
    st.info("No inspections yet at this time. Move the system clock forward.", icon=":material/schedule:")
    st.stop()
last = now.iloc[-1]
st.caption(f"What the system knows at {clock:%b %d %Y, %H:%M}. Latest inspection {last.time:%H:%M}: "
           f"measured {last.measured}.")

ev = info["evidence"]
rows = []
for s in [c[len("seen_"):] for c in d.columns if c.startswith("seen_")]:
    measured = not np.isnan(last[f"seen_{s}"]); has_last = not np.isnan(last[f"last_{s}"])
    E = ev.get(s, {}).get("E", float("nan"))
    rows.append({
        "Sensor": core.nice(s), "Group": core.sensor_group(s),
        "Status": "measured now" if measured else ("last reading used" if has_last else "no reading yet"),
        "Value used": last[f"seen_{s}"] if measured else last[f"last_{s}"],
        "Age (inspections)": 0 if measured else (int(last[f"stale_{s}"]) if has_last else None),
        "Evidence kept": None if np.isnan(E) else min(E, 1.0),
        "History trusted": "yes" if (np.isnan(E) or E >= 0.5) else "no",
    })
tab = pd.DataFrame(rows)
f = st.segmented_control("Show", ["All sensors", "Measured now", "From earlier readings"], default="All sensors", key="sens_filter")
if f == "Measured now":
    tab = tab[tab.Status == "measured now"]
elif f == "From earlier readings":
    tab = tab[tab.Status != "measured now"]
st.dataframe(tab, hide_index=True, alt="Every sensor's status, value used, age of the reading and evidence kept",
             column_config={"Value used": st.column_config.NumberColumn(format="%.3f"),
                            "Evidence kept": st.column_config.ProgressColumn(
                                min_value=0, max_value=1, format="%.2f",
                                help="Share of the sensor's fault evidence kept by its last earlier reading, estimated on "
                                     "training data only (the evidence gate). History is trusted at 0.5 or more.")})
st.caption("When a sensor is not measured in an inspection, the system uses its last earlier reading (AMA) and keeps it "
           "only if that reading still carries at least half of the sensor's fault evidence (evidence gate). On this "
           "compressor the readings change slowly, so every sensor's history is trusted.")

st.subheader("Inspection coverage, last 24 hours", anchor=False)
day = now[now.time > clock - pd.Timedelta("24h")]
cov = pd.DataFrame({"Group": list(core.groups()),
                    "Share of inspections": [day.measured.str.contains(g, regex=False).mean() if len(day) else 0
                                             for g in core.groups()]})
st.altair_chart(alt.Chart(cov).mark_bar().encode(
    x=alt.X("Share of inspections:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    y=alt.Y("Group:N", title=None, axis=alt.Axis(labelLimit=260)),
    tooltip=["Group", alt.Tooltip("Share of inspections:Q", format=".0%")]).properties(height=140),
    alt="Share of inspections in the last 24 hours that measured each sensor group")
st.caption("Each inspection measures one group, so each group is read in only about a third of inspections.")
