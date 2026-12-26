# Experiment 84 — Do changes in usage improve early warnings?

**Decision.** No rule among 21 beat 40 early warnings while keeping the adjusted upper false-alarm bound below 1%. The largest count came with excessive alarms. Retain Experiment 80 as a comparison for future studies.

## Design

The [SCANIA documentation](https://snd.se/en/catalogue/download/dataset/2024-34/2?filename=Scania_component_X_PdM.pdf&isDoc=y) describes histogram readings. A change in accumulated usage can reflect exposure. We tested whether changes in rates and the distribution across bins carry additional warning information. The 60 added inputs include validity indicators, rate changes and histogram comparisons (Hellinger distance and maximum bin change) over two intervals with checks for negative increments. The matched control zeros those inputs in the same architecture. Repeat uses another training seed.

The internal test cohort contains 664 repaired and 6,401 negative trucks. Count each truck once if either simulated schedule gives a warning within 24 time steps strictly before repair, or any alarm for negative trucks. This union describes two replays. See exp84_results.csv for each schedule separately. The suffix 30 adds an alarm to Experiment 82 using a separate calibration cutoff allowing up to 30 calibration exceedances. The combined alarm does not inherit an individual cutoff's guarantee.

| Rule | Early | Sensitivity | False alarms | Observed | Adjusted upper |
|---|---:|---:|---:|---:|---:|
| Experiment 80 |31|4.67%|40|0.625%|0.958%|
| Experiment 83 |40|6.02%|62|0.969%|1.368%|
| Matched control |16|2.41%|41|0.641%|0.977%|
| Diagnostic features |17|2.56%|36|0.562%|0.881%|
| Diagnostic repeat |21|3.16%|38|0.594%|0.920%|
| Matched30 |45|6.78%|74|1.156%|1.587%|
| Diagnostic30 |43|6.48%|74|1.156%|1.587%|
| Repeat30 |47|7.08%|76|1.187%|1.623%|

One-sided exact binomial bounds use 0.05/21 for the union endpoint. At most 42 false alarms qualify. These are exploratory checks assuming independent trucks. Repeated use of this cohort across experiments prevents a fresh population guarantee.

The same-seed feature comparison gained four and lost three warnings (exact paired two-sided p = 1). Repeat30 gained eight and lost one against Experiment 83 (p = 0.0391, Holm p = 0.3125 across 20 comparisons). It used more alarms. Neither comparison supports superiority under the requested constraint.

## Contribution and next test

[Two-stage LightGBM for Component X](https://file.techscience.com/files/onlinefirst/2025/12.9/TSP_CMC_73492/TSP_CMC_73492.pdf) already summarizes recent trends and missingness. The narrower hypothesis concerns whether valid changes between observed intervals add diagnostic value during partial inspection. The matched test gives insufficient support. No priority claim follows from this targeted search.

Freeze a single inspection schedule, candidate, comparator and calibration procedure before examining fresh trucks. Include a reproduced trend-based LightGBM baseline under identical observation and alarm rules. Compare paired early warnings against the strongest eligible baseline selected on development data. Report the paired interval, misses and alarm bounds. A new split of the same repeatedly examined trucks cannot supply independent confirmation.

## Reproduction

Run experiments/exp84.py with local SCANIA inputs, then experiments/exp84_eval.py with prediction caches from 81–84, then experiments/exp84_check.py. The last step uses only aggregate tables and verifies 63 result rows, 540 paired rows and prior controls. Raw data and individual predictions stay local.
