# Partial-inspection monitoring system (MetroPT-3 replay)

Live: https://partial-inspection-demo.streamlit.app

A condition-monitoring system for a machine whose inspections measure only some sensors, replaying the real
MetroPT-3 metro train air compressor through its recorded air leaks F2, F3 and F4. All pages share one system clock,
which can run on its own (Play).

| Page | What it does |
|---|---|
| Start here | the problem and key results in one minute, and one-click demo scenarios |
| Monitoring | status, risk index, active alarm, latest inspection, 48-hour risk trend |
| Inspection check | scores one inspection with the trained models; turn sensor groups on or off to see what history adds |
| Alarm log | alarm episodes, what triggered them, acknowledgement and notes, CSV and report export |
| Sensors | each sensor's value, whether measured or carried from an earlier reading, its age, evidence kept |
| Method comparison | current readings only vs AMA vs the combined rule, replayed side by side |
| Model card | training and calibration periods, inputs, thresholds, evidence gate, leakage safeguards |
| Validation | thesis results on all datasets, against which baselines, and their limits |
| About the system | how it works and what a plant deployment would add |

Models are trained only on data recorded before each test period; every alarm threshold is set on earlier normal
data. At 1 false alarm per day (the default) the numbers equal the thesis results. The saved models in `models/`
reproduce the experiment scores exactly.

- Start: double-click `run_demo.bat`, or `streamlit run demo/app.py`, or VS Code → Run and Debug → Run demo.
- Data and models: rebuilt with `python demo/build_demo_data.py` (a few minutes).
