# Independent test of the MetroPT-3 compressor replay

Open https://partial-inspection-demo.streamlit.app in a fresh browser window. Wake the app if prompted. No installation, login or personal data is needed. Use the recorded inspections supplied with the app. Allow five minutes.

## Tasks

Give the tester the public app link and the following task. Keep the answer key below for the observer.

Open Dashboard → Sensor comparison → Independent system test. For each of the three settings, enter the decisions displayed on the three cards and press Record observation. Complete all three settings, download the CSV and send it back with the browser name, time taken and any confusing step. No login, personal data or installation is required. A complete record contains nine rows. Investigate any row marked Check before using the system in the presentation.

Open Sensor comparison and start with the recorded leak at 21:00. Predict which alarm will change before each click. Keep the time fixed. Record the decisions, open Score details and compare the scores to the thresholds.

| Sensor selection | Current only | Current + history | Split rule |
|---|---|---|---|
| Original inspection | Miss | Detect | Miss |
| Add pressures | Detect | Detect | Detect |
| Read all groups | Detect | Miss | Detect |

The table is the observer's answer key. Let the tester try the controls before revealing it. A disagreement with this table is a functional issue to investigate. A missed leak matching the table is a model limitation.

Open Study results and select Engine tests. Verify that the selected stack averages 0.9651 on FD003 and 0.9542 on FD004. Choose one seed, download the table and compare the first row. Explain why visible-fault recall matters alongside hidden-fault recall. Return to Hidden faults.

Use Replay presets below the trend on Machine overview. Return to Dashboard between steps.

1. Choose Before the leak. Read the system clock and describe the current status.
2. Choose Alarm fires. Explain what the alert means. Check the Alarm log for the event.
3. Choose History catches the leak. Compare the current and history decisions. Change a sensor group and note the scores. Repeat step 3 from Dashboard to restore the recorded inputs.
4. Choose Full leak replay. Compare the three rules. Open Sensors, Performance and Model card. Find one reason a result on this compressor might differ on a new machine.

## Expected behaviour for the observer

The F3 replay starts at 09:30 on 5 June 2020 in step 1. Step 2 pauses at 12:00 with a replay alarm. Step 3 uses 21:00, when the history rule detects the recorded leak and the current-only rule misses it. Changing inputs should recalculate scores, although an alarm need not change. Step 4 shows the comparison through 7 June at 14:30. No page should show a traceback or fail to load.

This exercise checks usability and functional behaviour. It cannot establish statistical superiority. The replay illustrates the motivation for combining sources. The thesis evaluates learned stacking separately.

## Record one row per task

| Tester code | Browser and device | Step | Observed result | Pass, fail or needed help | Seconds | Suggested improvement |
|---|---|---|---|---|---|---|
| | | 1 | | | | |
| | | 2 | | | | |
| | | 3 | | | | |
| | | 4 | | | | |

Record any error text and the last action. Remove personal information from screenshots. Ask the tester to explain when history helped and whether they understood the alarm. Record their actual response.

## Presentation backup

From a configured Python environment at the repository root run `python demo/check_demo.py` to exercise the pages and presets. Run `python -m streamlit run demo/app.py` for local playback or double-click run_demo.bat on Windows. Install demo/requirements.txt first if using a fresh environment. Test the local copy before entering the presentation room.
