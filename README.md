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

## Map from research questions to scripts

**RQ1: Does the existing evaluation adequately capture the diagnostic difficulties caused by incomplete inspections?** (thesis Chapter 4)

| Sub-question | Script |
|---|---|
| Does the published AI4I-PMDI schedule ever leave a fault's own sensors unmeasured? | `exp1_history_methods.py` (audit row) |
| How much does performance change when only the inspection schedule changes and the records stay fixed? | `exp1` (scenarios S0, S1, S2, REF) |
| Do standard methods for missing values recover the loss? | `exp1` (imputation, indicators, per-group models, augmentation) |

**RQ2: How much can machine history compensate for missing observations, and where do the gains come from?** (thesis Chapters 4 and 5)

| Sub-question | Script |
|---|---|
| How much of the loss does the machine's history recover, for partly and fully hidden faults? | `exp1_history_methods.py`, `exp11_complete_with_history.py` |
| Does the gain come from the history itself or from a particular representation or model? | `exp41_unified_baselines.py` + `exp41_summary.py` (all baselines under one protocol: XGBoost/LightGBM native missing handling, mean/median/k-NN imputation + indicators, LOCF + indicators + temporal features, simple GRU, GRU-D; recall of hidden/fully hidden/visible faults at 1 false alarm per 100 with bootstrap intervals), `exp1` (LOCF with indicators), `exp26`, `exp34` (tuned GRU-D, causal Transformer), `exp2_shuffled_history.py` (another machine's history), `exp44_strong_baselines.py` + `exp44_summary.py` + `exp44_tables.py` (strong baselines on AI4I-PMDI, FD001 and FD002: six classifier families tuned inside every training fold by inner grouped CV, best family per fold, history window, tuned GRU with time gaps and tuned GRU-D) |
| What does history cost: recall on visible faults and alarm timing on real equipment? | `exp1`, `exp6_calibration.py`, `exp7_referral.py`, `exp24`, `exp27`, `exp28`, `exp29`, `exp32` |
| Does the gain hold on simulated engines and on real equipment? | `exp5_operating_conditions.py` (C-MAPSS), `exp10_metropt.py`, `exp12_metropt_stress.py`, `exp16_metropt_events.py`, `exp22_scania_full.py`, `exp30`, `exp33` (CARE) |

**RQ3: Which historical readings should be retained, and on what basis?** (thesis Chapter 5)

| Sub-question | Script |
|---|---|
| Is closeness of an old reading to the current value (R2) a sound criterion for keeping it? | `exp8_reliability.py`, `exp1` (R2 gate), `analysis/study1_stats.py` |
| How much fault evidence does an old reading keep, by sensor, age and operating condition, and is it the machine's own recent history that carries it? | `exp42_evidence_mechanism.py` (evidence retention by sensor/group, fault type x inspection group, hidden/partly/fully hidden/visible, outage length, age and elapsed days, condition change; relation to R2 and MAE; failure thresholds; figures via `fig_exp42.py`), `exp8_reliability.py`, `exp2_shuffled_history.py`, `exp12_metropt_stress.py`, `exp45_missing_schedule_grid.py` + `exp45_summary.py` + `exp45_tables.py` (systematic grid of outage length, outage rate and schedule on three datasets, gain by age of the replacing reading, train/test schedule change; `exp45_fig60.py` redraws the grid figure) |
| Does history stay useful under outages, schedule changes and different operating conditions? | `exp3_consecutive_missing.py`, `exp4_schedule_change.py`, `exp5_operating_conditions.py` |
| Can a selection rule fixed from training data be derived from the evidence, and what are its benefits and limits? | `exp23`, `exp25`, `exp31` (evidence gate, 10 schedules), `exp35` (finer gate by sensor and age), `exp36` (gate with a sequence model), `exp40_online_gate.py` (fixed against re-estimated gate), `exp43_gate_ablation.py` (no gate / R2 gate / static evidence gate / Oracle gate on AI4I-PMDI and FD002 raw and normalized, with bootstrap intervals; estimated evidence on MetroPT-3 and CARE) |

Tables for the revision of 16 Dec 2026 are generated from the result files by `experiments/tables_rev16dec.py`. Note: the number of processor threads given to XGBoost (`NJOBS`) changes the order of floating-point sums and can move a PR-AUC by up to about 0.003; `exp31` and `exp41` used 10 threads; `exp44` and `exp45` used one thread per job, run in parallel with `experiments/run_queue.py`.

Checks that no future information is used: `tests/`, `exp9_forward_in_time.py`, `exp1` (audit row).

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
