# MetroPT-3 replay demo

A replay of the real metro train air compressor (MetroPT-3) with its recorded air leaks F2, F3 and F4, in which
each ten-minute inspection measures only one of three sensor groups. It compares current readings only, AMA and
the combined alarm rule, with the same models, schedules and thresholds as the thesis (Sections 4.x and 4.14).

- Start: double-click `run_demo.bat` (or run `.venv\Scripts\python.exe -m streamlit run demo\app.py`).
- Data: `demo_data.pkl`, rebuilt with `python demo/build_demo_data.py` (about one minute).
- No test-period data is used for training or for setting alarm thresholds.
