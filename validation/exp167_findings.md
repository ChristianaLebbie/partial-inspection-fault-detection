# Experiment 167 | Sensor faults versus genuine deterioration

No tested rule achieved seven or fewer false alarms on 772 nonurgent flights while preserving all 25 first warnings. These are the DS08 engines from Experiment 165, examined again. This is an exploratory paired stress test.

## Design

See [protocol](exp167_protocol.md). The clean reference reproduced 582 urgent calls, 27 false alarms and 25 first warnings. On alternating scheduled flights, change T30 or Ps30 separately after operating-condition adjustment. Add positive or negative bias, a linear drift rising over the first 20 measured visits, or intermittent offsets with probability 0.35. Affected readings shift by up to four standard deviations estimated from the first ten training flights. Each trajectory is replayed from its start. These are synthetic errors in flight averages, not independently timed failures of physical sensors.

Use the five other scheduled channels to reconstruct the target with ridge regression fitted on healthy and degrading histories. Replace a reading if its absolute discrepancy exceeds the 99th percentile on calibration engines. Recompute historical features after replacement. The companion classifier excludes both target channels and their histories. Confirmation requires its agreement. Urgency means at most 30 flights remaining. Outside that window, separate flights fully marked healthy from those with degradation using the supplied health label for evaluation only.

## Findings

| Channel | Clean readings incorrectly flagged | Bias detected | Drift detected | Intermittent detected |
|---|---:|---:|---:|---:|
| T30 |5/769|10/1538|10/1538|4/552|
| Ps30 |418/778|1551/1556|1470/1556|586/586|

The high Ps30 sensitivity accompanies frequent false flags. The T30 discrepancy cutoff exceeded the injected bias amplitude. Neither channel provides a reliable fault discriminator under this calibration. A sensor flag and an equipment urgency alarm are different outcomes.

| Rule across 12 injected scenarios | Corrections | New errors | True calls lost | True calls recovered |
|---|---:|---:|---:|---:|
| Replacement |207|169|141|138|
| Replacement plus confirmation |297|578|570|78|
| Companion only |586|564|538|370|

Counts compare each rule against retaining corrupted observations, repeatedly evaluating the same flights. Replacement reduced overall errors by 38 but lost three true calls on balance. All observed false urgency alarms occurred during nonurgent degradation. With clean data, confirmation reduced false alarms from 27 to 16 and preserved only nine first warnings. The 1% target was missed. Treat genuine deterioration outside the chosen urgency window separately from evidence that a sensor has failed. Recalibrating by channel on a representative fleet and checking delayed alerts would be more informative than selecting the largest raw detection count.

## Reproduction

    python experiments/exp167.py ../exp165_verified.pkl
    python experiments/exp167_check.py

Use the verified reduced N-CMAPSS archive described in Experiment 165. The checks reconcile 1,400 engine-by-scenario and rule rows. The detector file reports thresholds in residual units. Clean controls are duplicated by target and excluded from the 12-scenario totals.
