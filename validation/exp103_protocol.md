# Experiment 103 | Frozen switch-only rule

Freeze Experiment 102 switch-only at 73cdc7b. Recreate FD002-only training seed 0, mask 100. Replay 101100 for reproducibility and exclude from inference. Generate 20 unseen uniform random schedules 103000–103019 in Experiment 101 row order. No target fitting or tuning. Compare with ordinary stacking on the same masked data. All five cohorts are required, including both truncated sets.

Primary: mean cycle AP change per cohort across schedules, RUL <=30. Resample whole engines jointly across methods and schedules 5000 times (seed 103100 plus cohort index), two-sided 99% percentile intervals for five contrasts. Require all five lower bounds positive. Secondary: exact two-sided sign tests of schedule wins excluding ties, Bonferroni across five. This tests fresh masks conditional on existing engines, not independent engines. Do not replace the primary test with this endpoint. No FD004.
