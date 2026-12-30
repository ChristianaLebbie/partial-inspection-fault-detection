# Experiment 146 | Can degradation speed distinguish early from imminent failure?

**The extra training histories helped, but no tested rule preserved all true warnings while meeting the 1% equipment false-alarm limit in every condition.** Keep the original warnings during a preliminary review. The remaining-life estimate is useful for review, not validated as a reason to cancel an alert.

## Results

| Evidence | Calibration rule | Conditions at most 1% | Worst rate | True decisions lost | First intact warnings lost | False alarms cleared | Net errors avoided |
|---|---|---:|---:|---:|---:|---:|---:|
| Smoothed level | Protect |21/30|1.2339%|527|19|213|-36|
| Trends | Protect |24/30|1.1417%|545|20|5406|5139|
| Trends plus source histories | Protect |24/30|1.1722%|407|14|4372|4243|
| Smoothed level | Budget |30/30|0.9922%|25211|801|12109|-12824|
| Trends | Budget |29/30|1.0234%|2621|96|10406|8063|
| Trends plus source histories | Budget |29/30|1.0068%|2404|83|10846|8720|

All rules keep the same 339 recoveries and 61 added false alarms from Experiment 139. Across 15 schedules with and without simulated corruption, the original model raised 59,919 false alarms in 5,913,875 negative decisions. Counts repeat observations on 218 engines. Net errors avoided gives a missed positive and a false alarm equal cost. First warnings are the first correct alert within the target window per sensor, schedule and engine on unaltered histories (6,522 total). The single method passing all conditions lost the most true warnings and increased total errors.

## What adding data changed

The augmented budget rule improved on trends alone by 217 fewer true decisions lost, 13 fewer first alerts suppressed and 440 more false alarms cleared. Under the protective calibration rule the extra data reduced true losses by 138 but cleared 1,034 fewer false alarms. The direction of benefit depends on the intended use.

The augmented budget rule cleared 7,464 false alarms 31–45 cycles before failure and 3,382 earlier. It still produced 45,934 alerts among 491,800 decisions in that near-boundary band (9.34%). These alerts remain false alarms by the original definition. An engine can be degrading before entering the final 30 cycles.

The one failed condition was j=10 (Experiment 142 schedules, seed 131001, corrupted). There were 3,703 false alarms among 367,782 negative decisions against a maximum of 3,677. In that condition alone 41 previously correct positive decisions were lost. The cutoff was not adjusted to those outcomes.

## Design and reproducibility

The auxiliary model predicts remaining useful life capped at 100 cycles from operating settings, elapsed cycle number and scheduled observations of 12 channels, excluding both suspect channels m7 and m12. No additional inspections are assumed. The level model uses a short exponentially weighted history. Trend features include short versus long histories, 12-cycle changes, changes in that rate and departures from a running initial reference through cycle 25. Earlier values are never backfilled with later observations. Cycle number is elapsed time, not a fraction of engine lifetime. Future life enters only the training and scoring labels.

The same operating-mode normalization for all three variants comes from the first 40 cycles of the FD002/FD004 fit engines. The augmented regression also uses their complete scheduled trajectories (305 engines, 69,057 cycles). These are additional examples for this regression, not newly collected or independent validation engines. Each source history enters once, whereas PHM08 training histories have three inspection draws.

Five grouped PHM08 folds follow Experiment 143. Train on three folds from the original schedules, calibrate on a fourth and score only the fifth across all schedules. Rotate held-out folds. The protective cutoff is the largest estimated life at a correct original calibration warning. The budget cutoff targets 0.9% in each calibration condition, using the strictest cutoff across conditions. Original positive calls are withdrawn only above the cutoff. No test tuning. Column j indexes sets 138, 139, 140, 142 and 144 in order, with three seeds per set. Negative decisions use remaining life above 30. These are previously studied simulations. No population guarantee or priority claim follows.

From the repository root with the prior five replay caches and original data files run

    python experiments/exp146.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new ../exp144_new
    python experiments/exp146_check.py

Checks compare the denominators, original alarms, recovered calls, first alerts and added alarms with Experiment 145. A synthetic perturbation checks that later observations do not change earlier features or features for another engine.

## Additional evidence worth collecting

The highest-value data would be timestamped independent reference measurements at disputed visits, verified sensor calibration or repair records, and actual component fault or maintenance outcomes. These can distinguish a sensor error from a real change before the failure window. [N-CMAPSS](https://www.mdpi.com/2306-5729/6/1/5) offers simulated degradation under real flight conditions for a separate transfer study. It would require a new observation and labeling protocol and does not itself verify sensor faults in these engines.
