# Experiment 138 | Does the protected alarm transfer to PHM08?

**The frozen Experiment 137 rule exceeded the 1% equipment false-alarm limit on complete histories.** Do not deploy the cutoff as a guarantee. No threshold was adjusted on PHM08. A positive means at most 30 remaining cycles, not a directly observed mechanical defect. All counts are repeated inspection decisions from simulations, not distinct failures.

## External results

The 218 run-to-failure engines are separate from fitting and calibration in 134–137 but were used in older thesis experiments. The additional challenge test file gave 212 eligible negative-only histories after excluding six short records. Every eligible reading has at least 31 later observed cycles. Hidden failure dates were not imputed. The constant stage code for this second analysis generates one drift ramp per eligible prefix and never enters the predictor. No exact sensor-vector matches were found between either file and the eight C-MAPSS tables or between PHM files. This is simulation transfer, not independent field validation.

| Frozen 137 | Negative decisions | False alarms | Rate | One negative draw per engine | Upper 95% |
|---|---:|---:|---:|---:|---:|
| Complete, unaltered |78359|1881|2.4005%|6/218|5.36%|
| Complete, perturbed |1104450|18505|1.6755%|2/218|2.86%|
| Prefix, unaltered |46301|97|0.2095%|0/212|1.40%|
| Prefix, perturbed |652836|827|0.1267%|1/212|2.22%|

The exact one-sided binomial endpoints concern a random negative decision per engine under independent representative sampling. They are separate, unadjusted checks. Neither cohort certifies the limit. Do not pool unlike windows.

## What happens when the suspect sensor is removed?

Fixed operating rules on complete, perturbed histories. Recoveries and losses relative to retaining the actual observed reading among 189,906 positive decisions. The last loss column counts those also correctly warned before injection. False alarms are measured on negatives. The methods operate at different rates.

| Rule | Recovered | Lost | Also correct before injection | False-alarm rate |
|---|---:|---:|---:|---:|
| Retain |0|0|0|0.9974%|
| Exclude on every inspection |2444|5414|1997|0.7807%|
| Replace on every inspection |1059|4851|862|0.7606%|
| Exclude if flagged |1187|3723|1082|0.7951%|
| Replace if flagged |607|3580|551|0.7806%|
| Protect existing warning, exclude if flagged |1187|0|0|1.0531%|
| Protect existing warning, replace if flagged |607|0|0|1.0311%|
| Frozen 137 protected augmentation |13992|0|0|1.6755%|

Exclusion uses the classifier trained without the target. Replacement substitutes its predicted value. Flagged actions use the frozen Experiment 135 detector threshold. Protected actions retain any original warning. Frozen 137 uses continuous detector information to add warnings without physically replacing a reading. It added 7,489 false alarms relative to retention. Retaining was the only compared rule with zero new misses and an observed rate at most 1% on complete corrupted histories. Its 11,016 false alarms left room for just 28 more under the empirical budget.

On unaltered histories there were 1,304 first true warnings across engine, schedule and target combinations. Unconditional exclusion suppressed 133 at that inspection and replacement suppressed 77. Flag-triggered exclusion suppressed one, flagged replacement zero. These counts do not assert permanent loss. All protected strategies preserved every first warning by construction.

## Why the rate changed

Post hoc timing audit: 15,013 of 18,505 perturbed false alarms (81.1%) and 1,511 of 1,881 unaltered false alarms (80.3%) arose 31–45 cycles before failure. Only two perturbed and zero unaltered false alarms arose beyond 100 cycles. The full histories include late degradation that a prefix can miss. This pattern is consistent with premature equipment warnings. It does not identify their cause or justify changing the endpoint. Keep the 30-cycle definition.

## Originality and scope

[NASA engine sensor accommodation](https://ntrs.nasa.gov/api/citations/19920013267/downloads/19920013267.pdf) already uses omission and estimated replacement. [Context-aware fault diagnosis](https://www.mdpi.com/1424-8220/21/2/617) also precedes this work. The contribution worth testing is the distinction between sensor discrepancy and the diagnostic cost of acting on it under incomplete inspection. The paired loss audit and timing analysis show how many genuine early warnings disappear, even when sensor substitution lowers false alarms. This is evidence for the research question, not a claim of first publication or general superiority. Reproduce the closest algorithms head-to-head on unused data before making a priority claim.

## Reproduction

Use Experiment 136 replay arrays and the recorded Experiment 135 and 137 CSV cutoffs. [NASA PHM08](https://data.nasa.gov/dataset/phm-2008-challenge) data were obtained through the [RUL-Net mirror](https://github.com/LahiruJayasinghe/RUL-Net/tree/master/PHM08). The trainer checks mirror file hashes, not identity with a separate NASA archive. Store train.txt as data/exp96_mirror.txt and test.txt as ../phm_test.txt. From the project root use new cache directories.

    python experiments/exp138_prepare.py ../exp138_cache
    python experiments/exp138_prepare.py ../exp138_prefix ../phm_test.txt
    python experiments/exp138.py ../exp136_cache ../exp138_cache ../exp138_prefix
    python experiments/exp138_check.py

Only aggregate results are published.
