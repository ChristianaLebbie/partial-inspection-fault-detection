# History-Informed Machine Fault Identification Under Incomplete Sensor Observations

Code, results and an interactive demo for the master's thesis of Christiana Lebbie (Huazhong University of
Science and Technology, supervisor Assoc. Prof. Jing Xu).

When an inspection measures only some of a machine's sensors, a fault that shows up in an unmeasured sensor is
invisible in the current record. The thesis investigates how incomplete inspections affect fault identification
and quantifies the value and limitations of a machine's own history: it shows that a benchmark with missing values
need not represent this difficulty, that each sensor's last earlier reading (AMA) recovers much of the lost
evidence (the gain comes from the history itself, not from AMA's form), and that history should be judged by the
diagnostic evidence it keeps rather than by how well it reconstructs the current value. As a further contribution,
a static evidence gate fixed on training data keeps only histories that retain their evidence. Every number and
figure in the thesis is produced by the scripts here.

## Interactive demo

**Live app: https://partial-inspection-demo.streamlit.app**

`demo/app.py` is a small condition-monitoring system that replays the real MetroPT-3 metro train air compressor
through its recorded air leaks, with each ten-minute inspection measuring only one of three sensor groups. It has a
monitoring dashboard, an alarm log with CSV export, a sensor view (what was measured, what is carried from earlier
readings and how old it is), a side-by-side method comparison, the validation results and an adjustable alarm
sensitivity. Models are trained only on data recorded before each leak, and every alarm threshold is set on earlier
normal data. See `demo/README.md`.

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

On Windows you can also double-click `demo/run_demo.bat`, or in VS Code choose **Run and Debug → Run demo
(Streamlit)**. The demo's data files are rebuilt with `python demo/build_demo_data.py`.

## Run the experiments

```bash
pip install -r requirements.txt     # Python 3.11 or later
./run_all.sh                        # the main experiments, a few hours on a laptop
```

Each experiment can also be run on its own, e.g. `python experiments/exp1_history_methods.py`.
Results are written to `results/` (CSV).

## Leakage safeguards

* `tests/test_no_future_leak.py` checks every history feature against a brute-force reimplementation and
  verifies that changing any present or future observation (or any other unit's data) leaves a record's
  features unchanged. Records with identical timestamps are treated as simultaneous.
* Cross-validation is grouped by machine, engine, truck or turbine; thresholds, calibrators, the gates and
  condition normalisation are fitted on training units only.
* `exp9_forward_in_time.py` (AI4I-PMDI), `exp10_metropt.py`, `exp16_metropt_events.py` and
  `exp29`/`exp32` (MetroPT-3) train only on data recorded before the test period.
* Labels are never an input to any feature.

## Map from questions to scripts

| Question | Script |
|---|---|
| Compare with LOCF and simple trend/window methods | `exp1_history_methods.py` |
| Which historical information remains reliable? | `exp8_reliability.py`, `exp1` (gate), `analysis/study1_stats.py` |
| Shuffled historical associations | `exp2_shuffled_history.py`, `exp12_metropt_stress.py` |
| Consecutive missing observations | `exp3_consecutive_missing.py` |
| Changes in acquisition schedule | `exp4_schedule_change.py`, `exp1` (scenario S2) |
| Different operating conditions | `exp5_operating_conditions.py` (C-MAPSS FD001-FD004) |
| Strictly no future observations | `tests/`, `exp9_forward_in_time.py`, `exp1` (audit row) |
| Real (non-synthetic) data | `exp10_metropt.py`, `exp12_metropt_stress.py`, `exp16_metropt_events.py` |
| History when nothing is missing (why it helps) | `exp11_complete_with_history.py` |
| Probability calibration | `exp6_calibration.py` |
| Referral strategies under the same review budget | `exp7_referral.py` |
| Full SCANIA fleet (23,550 trucks) | `exp22_scania_full.py` |
| Evidence-gated history (10 schedules) | `exp23`, `exp25`, `exp31`; finer gate by sensor and age: `exp35` |
| Tuned GRU-D and causal Transformer | `exp26`, `exp34`; hybrid with the evidence gate: `exp36` |
| Earlier alarms on the real compressor | `exp24`, `exp27`, `exp28`, `exp29`, `exp32` |
| Second real dataset (CARE wind farm A) | `exp30`, `exp33` |

## Data

| Dataset | Source | Licence | In this repository |
|---|---|---|---|
| AI4I 2020 | UCI dataset 601, Matzka (2020) | CC BY 4.0 | yes, `data/ai4i2020.csv` |
| AI4I-PMDI | figshare doi:10.6084/m9.figshare.24718428, Autran et al. (2024) | CC BY 4.0 | yes, `data/AI4I-PMDI.csv` |
| C-MAPSS | NASA Prognostics Data Repository, Saxena et al. (2008) | public | no: place `train_FD00x.txt` in `data/cmapss/` |
| MetroPT-3 | UCI dataset 791, doi:10.24432/C5VW3R, Davari et al. (2021) | CC BY 4.0 | 10-minute aggregate, `data/metropt_10min.csv` |
| SCANIA Component X | researchdata.se 2024-34, Kharazian et al. (2025) | CC BY 4.0 | no: run `get_scania.py` |
| CARE wind farm A | Zenodo 14006163, Gück et al. (2024) | CC BY-SA 4.0 | no: download the zip into `data/` |

MetroPT-3 failure windows (air leaks) are the four intervals reported by the dataset authors, as reproduced in
public analyses of the dataset; see `src/pfi/data.py`. The raw MetroPT-3 CSV (218 MB) is not included: download it
from UCI and place `MetroPT3(AirCompressor).csv` in `data/metropt_raw/`. The demo data in `demo/` is derived from
MetroPT-3 (CC BY 4.0).

## Layout

```
src/pfi/       data loading, schedules, strictly-past history, methods, gates, models, evaluation
experiments/   one script per experiment
analysis/      statistics and figures
demo/          interactive Streamlit replay of MetroPT-3
tests/         no-future-leak and correctness checks
results/       CSV outputs
figures/       thesis figures
```
