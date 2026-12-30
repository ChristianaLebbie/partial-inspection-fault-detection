# Experiment 150 | Frozen warning policy on 707 external engines

The frozen method met both false-alarm limits in all 30 pooled conditions. It downgraded 1,201 of 3,191 first genuine warnings (37.64%). Eight fleet-specific conditions breached 1% at 31–45 cycles. The method does not meet the joint goal of preserving warnings and controlling false alarms in every fleet.

| Method | Worst overall | Worst 31–45 | Both bands pooled | Both bands by fleet | True urgent decisions | False alarms | First lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retain |0.3247%|8.7922%|0/30|1/120|175891|42447|0|
| Guard |0.3256%|8.8226%|0/30|1/120|176158|42622|0|
| Confirmation only |0.0448%|0.5258%|30/30|113/120|131770|5615|1201|
| Frozen |0.0448%|0.5258%|30/30|112/120|132037|5790|1201|

All four methods passed the overall pooled limit 30/30. The frozen rule passed the overall fleet limit 120/120. Its worst pooled rate above 45 cycles was 0.0362%. Across 386,973 positive and 15,457,755 negative inspection decisions, it cleared 36,832 false alarms and recovered 267 positives relative to retention, while losing 44,121 positive decisions and adding 175 false alarms. That is 37,099 corrections against 44,296 new errors, or 7,197 more errors with equal costs.

| Fleet | Both bands | Worst 31–45 | First lost / eligible | Recovered | Lost positive decisions |
|---|---:|---:|---:|---:|---:|
| FD001 |28/30|1.4249%|86/447|25|2278|
| FD002 |27/30|1.2852%|560/1433|81|19246|
| FD003 |27/30|1.4286%|176/336|77|8305|
| FD004 |30/30|0.1766%|379/975|84|14292|

## What does switching add?

Against confirmation alone, the guard adds 267 correct urgent calls at a cost of 175 extra false alarms. Correct additions versus extra false alarms were 134 vs 80 for bias, 88 vs 65 for drift, 45 vs 27 for intermittent faults and 0 vs 3 on intact readings. All first-warning losses came from the confirmation gate. The 92 net corrections relative to confirmation alone are repeated observations at unequal achieved rates. Statistical superiority has not been demonstrated.

[NASA's prior propulsion work](https://ntrs.nasa.gov/api/citations/19920001799/downloads/19920001799.pdf) already addresses sensor fault accommodation. The candidate paper contribution is to separate the evidence for adding a warning from the evidence for withdrawing one and evaluate first-warning harm under partial observation. The results support investigating this distinction. They do not establish originality or the superiority of the combined policy. A decisive test would compare withdrawal against a protected first-warning policy on previously unused trajectories, at matched achieved rates, with engine-level uncertainty and delay to the next warning.

## Scope and reproducibility

The 707 truncated NASA C-MAPSS test trajectories (100 FD001, 259 FD002, 100 FD003, 248 FD004) have published endpoint life offsets. We added the observed cycles remaining to each offset. They are separate from the Experiment 149 fitting and calibration engines. Exact ten-cycle prefixes including settings and sensor values did not match any of the four training files or the PHM08 training file. Earlier work including Experiment 134 already evaluated these test cohorts. This is a transfer check with new schedules on previously studied engines. It cannot establish independent replication on project-naive equipment. [NASA](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/) withholds PHM08 challenge RUL labels, precluding equivalent scoring there.

We rebuilt the five Experiment 149 boundary models using the same training folds, weight of four for 16–45 remaining cycles and 140 boosting iterations. Saved 0.6% calibration cutoffs were used unchanged. There were no saved fitted binaries to compare bit for bit. For external application we assigned each engine once to one of the five model and threshold pairs by a seeded permutation (150), keeping that assignment for all replays. We used the established Experiment 138 diagnostic and residual models with source-only calibration, Experiment 135 sensor thresholds and Experiment 139 three-visit agreement. No external outcomes were used to select thresholds. Remaining life defines outcome and simulated corruption stages only.

We tested m7 and m12 under 15 new partial inspection schedules (150000–150014), each with unaltered readings and simulated bias, drift and intermittent faults pooled as one corrupted condition. The 30 pooled conditions reuse engines. The 120 fleet-specific results are an additional breakdown. Overall rates count urgent calls more than 30 cycles before failure divided by inspections in that window. The stricter test separately requires at most 1% in cycles 31–45 and above 45. A first warning is the first true positive under retention per engine, target and uncorrupted schedule. Downgrade means loss of urgent status, not proof of a missed engine failure. Truncated histories cannot capture all later warnings.

Retain uses the observed reading. Guard preserves it and adds warnings for suspect readings when exclusion and replacement agree on three recent visits. Confirmation alone only downgrades existing alerts. Frozen combines confirmation with the guard additions. Counts compare to retain. Corrected decisions equal recovered positives plus cleared false alarms. Newly incorrect decisions equal lost positives plus added false alarms. The detector was evaluated with simulated faults, not naturally labeled sensor failures.

Run `python experiments/exp150.py` then `python experiments/exp150_check.py` in the project environment with the existing C-MAPSS training files, exp64_external test files and offsets, exp96_mirror.txt and saved threshold tables. Cell codes 0–3 mean unaltered, bias, drift and intermittent. Rates in CSV files are fractions.
