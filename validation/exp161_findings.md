# Experiment 161 | What can an extra inspection recover?

The [planned test](exp161_protocol.md) recovered nine first warnings but triggered 26 false alarms. The best observed zero-alarm option recovered four. No global threshold on either follow-up score can recover nine with zero alarms on this split.

## Evidence and cost

Reproduce the 423 calibration and 284 evaluation engines from Experiment 159, with the exploratory 95% rule from Experiment 160 frozen. Request follow-up only when maximum-margin confirmation accepts and that rule declines. All existing calls survive. For m7 visits read groups B and C without m12. For m12 visits read A and B without m7. These eight same-cycle readings were absent from the scheduled group. Historical readings can overlap and the channels are correlated. This simulates additional measurement from complete C-MAPSS records and assumes healthy companion sensors and no acquisition delay.

Fit gradient boosting on official training trajectories using the eight readings and operating settings, with urgency at 30 or fewer cycles remaining. Recreate and verify schedule, engine and cycle alignment before scoring. Across repeated scenarios there were 765 follow-up requests on 25 evaluation engines (6,120 simulated readings). Only two engines contributed nonurgent requests. Counts include repeated schedules, targets and injected scenarios. First warnings use intact histories only.

| Rule | First warnings retained of 1,427 | True urgent decisions | False alarms |
|---|---:|---:|---:|
| Frozen 160 |458|35971|0|
| Joint 0.25 |468|36691|26|
| Joint 0.50 primary |467|36665|26|
| Joint 0.75 |462|36542|0|
| Joint 0.90 |460|36397|0|
| Both groups 0.50 exploratory |463|36435|13|

The primary change was +9 first warnings (paired 95% engine interval 2 to 18), +694 true urgent decisions (352 to 1,109) and +26 false alarms (0 to 65). Equal totals with maximum do not imply identical warnings. Ten maximum-only opportunities remained at baseline. The 0.75 control still lost 965 original first warnings. All methods passed the 120 original 1% checks. Each extension passed 1,197 of 1,200 checks across ten overlapping five-fold repetitions. The frozen baseline already failed three checks. Adding calls cannot repair those violations.

## Why threshold adjustment stops helping

After the primary run we trained separate four-sensor models and required both scores to pass. For each approach we also counted genuine first warnings scoring strictly above the largest nonurgent request score. This retrospective bound was four for joint scoring and three for two-group agreement with a common cutoff. The bound uses evaluation labels only for diagnosis. It is specific to these scores and requests. Further threshold searches cannot meet both targets.

## Contribution and limits

[EDDI](https://proceedings.mlr.press/v97/ma19c/ma19c.pdf) studies the value of acquiring additional features. [Prior sensor fault work](https://scholars.ln.edu.hk/en/publications/detection-and-identification-of-faulty-sensors-with-maximized-sen/) studies detection and reconstruction. The candidate contribution here is to measure the value of an extra inspection specifically when switching risks suppressing an early warning, counting recovered warnings and false alarms per acquisition. These references do not establish priority. The experiment tests a confirmation step on familiar engines. A stronger comparison would allocate the same reading budget to alternative acquisition policies on unseen engines and compare paired retain and exclude outcomes.

## Reproduce

    python experiments/exp161.py ../exp151_cache
    python experiments/exp161_check.py

Uses local data/cmapss training and data/exp64_external test files. The paired CSV subtracts each comparator from extra50. Queries in reference rows denote potential requests. The reference rules consume no extra readings.
