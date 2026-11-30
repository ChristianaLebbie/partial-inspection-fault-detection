# Partial-inspection monitoring system (MetroPT-3 replay)

Live: https://partial-inspection-demo.streamlit.app

A condition-monitoring app for a machine whose inspections measure only some sensors, replaying the real MetroPT-3
metro train air compressor through its recorded air leaks F2, F3 and F4. All pages share one system clock.

| Page | What it shows |
|---|---|
| Monitoring | status, risk index, active alarm, latest inspection, 48-hour risk trend |
| Alarm log | alarm episodes, what triggered them, maintenance record, CSV export |
| Sensors | each sensor's value, whether it was measured or carried from an earlier reading, its age, evidence kept |
| Method comparison | current readings only vs AMA vs the combined rule, replayed side by side |
| Validation | thesis results on all datasets, and their limits |
| About the system | how it works and what a plant deployment would add |

Models are trained only on data recorded before each test period; every alarm threshold is set on earlier normal
data. At 1 false alarm per day (the default) the numbers equal the thesis results.

- Start: double-click `run_demo.bat`, or `streamlit run demo/app.py`, or VS Code → Run and Debug → Run demo.
- Data: `demo_runs.parquet`, `demo_calib.parquet`, `demo_meta.json`, rebuilt with `python demo/build_demo_data.py`.
