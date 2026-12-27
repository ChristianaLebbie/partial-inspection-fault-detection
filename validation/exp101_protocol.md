# Experiment 101 | Single-source transfer

Fit every learned component on FD002 only, seed 0. No FD004. Primary evaluation uses complete FD001, FD003 and PHM08 trajectories exclusively as held-out populations. Secondary evaluation on the two truncated FD001 and FD003 test sets is reported separately. All are previously explored benchmarks. No tuning on new scores. Use the Experiment 100 FD002 base procedure and schedule seed 101100 for concatenated targets in the order above.

Train the regular-cycle Experiment 94 bounded correction only on FD002 Experiment 57 out-of-fold inputs. To limit extrapolation, clip correction features to source 0.5th and 99.5th percentiles before scaling, for both full and generic models. Retain the ordinary stack as primary control. Include generic bounded correction and anchor as diagnostics. No target adaptation or target statistics in fitting.

Use all-cycle average precision for RUL at most 30. Require positive paired lower bounds against stacking separately in all three primary populations. Resample engines with replacement 10000 times per population using seeds 101000–101004, Bonferroni two-sided 98.333% intervals across three primary comparisons and 97.5% across two secondary comparisons. Compare generic separately using the same family structure. Do not pool populations or replace failures.
