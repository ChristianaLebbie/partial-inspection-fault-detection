# Experiment 154 | Independent DS02 transfer protocol

Written before examining test performance. Use the public NASA/ETH N-CMAPSS DS02-006 flight data. Require a verified mirror checksum and the published six versus three engine split. Fit on 2, 5, 10 and 16, calibrate only on 18 and 20, evaluate only on 11, 14 and 15. No test adaptation after scoring. Engine identifiers are grouping keys. No virtual sensors, health parameters or health-state labels as predictors. Use one end-of-flight inspection. A positive has 30 or fewer cycles remaining. Compare false alarms at 31–45 and above 45 cycles and overall. Empty denominators are unassessed.

## Domain adaptation

The C-MAPSS weights cannot be applied to DS02 columns directly. Preserve the Experiment 152 confirmation principle and 50% specialist weight for stable conditions versus 25% otherwise. Adapt the base learners and operating-history definition to small-sample flight data. Measure T30 and Ps30 separately. Remove the expected response to altitude, Mach, throttle and inlet temperature using fit-only regression, then average residuals within each flight. Sample six of twelve companion sensors per flight across 15 reproducible schedules. Use current and past observations only. Define stability by a small shift in flight conditions from recent history, with the cutoff learned from fit data. Compare fixed specialist weights 25% and 50%, plus the pooled model alone. Compare on identical candidate warnings and sensor faults.

Test intact observations and simulated bias, gradual drift and intermittent errors of both signs (two fit standard deviations) from flight 11. Group injected replays together for the 15 × 2 condition assessment. Evaluate on every post-onset flight including intermittent gaps. Retain the observed warning as reference. Add an alert for persistent agreement between exclusion and substitution in the presence of a discrepancy. Require confirmation for original alerts. Train compact regularized classifiers because only four engines are available for fitting. Include no-switch and no-addition comparisons to distinguish confirmation from switching.

## Endpoints

Report all test results at frozen calibration cutoffs first. Set confirmation thresholds from the most restrictive calibration condition for a 1% negative allowance in each life band. Count any downgrade as lost. Report corrected and newly lost true calls, false alarms and intact first true warnings per engine, schedule and target. Separately evaluate retrospective exact matched false-alarm counts across four confirmation rules with fixed additions. Choose the largest common attainable count within both limits, preserving ties. Mark impossible matches explicitly. Retrospective thresholds cannot certify prospective performance.

The primary comparator is fixed 25% weighting. Compare net first warnings retained, then all true calls. Do not infer independent samples from replicated schedules or injected errors. Use an exact paired two-sided sign test at engine level on the primary endpoint. With three non-tied engines even unanimous improvement gives p=0.25. Originality requires further comparison beyond this dataset.

