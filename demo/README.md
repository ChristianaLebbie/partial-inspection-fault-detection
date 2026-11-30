# Partial-inspection monitoring system (MetroPT-3 replay)

Live: https://partial-inspection-demo.streamlit.app

A condition-monitoring system for a machine whose inspections measure only some sensors, replaying the real
MetroPT-3 metro train air compressor through its recorded air leaks F2, F3 and F4. All pages share one system clock,
which can run on its own (Play).

| Page | What it does |
|---|---|
| Dashboard | status, risk index with trend, active and open alarms, recent alarms, sensor groups |
| Inspection check | scores one inspection with the trained models; turn sensor groups on or off |
| Alarm log | alarm episodes, trigger, acknowledgement and notes, CSV and report export |
| Sensors | each sensor's value, measured now or from history, its age, evidence kept |
| Method comparison | current readings only vs AMA vs the combined rule, replayed side by side |
| Performance | results on all datasets and against deep sequence models |
| Model card | training and calibration data, inputs, thresholds, evidence gate, safeguards |

The sidebar holds the system clock (with Play), a "Jump to" menu for demo moments, and the settings
(test period, inspection schedule, alarm rule, false alarms per day).

Models are trained only on data recorded before each test period; every alarm threshold is set on earlier normal
data. At 1 false alarm per day (the default) the numbers equal the thesis results. The saved models in `models/`
reproduce the experiment scores exactly.

- Start: double-click `run_demo.bat`, or `streamlit run demo/app.py`, or VS Code → Run and Debug → Run demo.
- Data and models: rebuilt with `python demo/build_demo_data.py` (a few minutes).
