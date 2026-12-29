# Experiment 136 | Does sensor reliability improve equipment warning decisions?

## Two different answers

At a matched 28,833 false alarms among 2,883,372 negative corrupted replays, the combined model detected 51,290 of 72,714 positives (70.54%). It retained all 32,022 original true warnings by construction. Relative to leaving the original threshold alone it recovered 19,268 positives at the expense of 20,674 extra false alarms. Thus spending the full budget increased total errors by 1,406 if both errors cost the same. This comparison measures ranking under a fixed budget, not a reason to raise alert volumes.

| Matched comparator | Extra detections from combined | Adjusted interval in decisions |
|---|---:|---:|
| Detector-weighted margins |796|332 to 1,291|
| Ordinary stacking |1,046|605 to 1,517|
| Same model without detector score |1,401|861 to 1,968|
| Either margin |1,345|817 to 1,962|
| Average |921|451 to 1,423|
| Excluded margin |896|341 to 1,487|
| Original margin |1,587|1,007 to 2,236|

For the frozen operating rule, the original model alone consumed 3,911 of 382,638 negative calibration decisions (1.0221%), exceeding the allowed 3,826 by 85. All protected policies therefore declined to add warnings and tied on the test set at 8,159 false alarms and 32,022 detections. An infinite cutoff means no additions. The matched cutoff also produced 3,039 false alarms in 204,611 unaltered negative replays (1.485%). Neither result establishes a future 1% limit.

The score ablation supports incremental value beyond a two-margin stack in this replay. The detector score also carries history and context, so the data cannot attribute the gain solely to identifying faulty sensors. For a future trial, reserve a separate budget for additions before fixing the original cutoff, retain the current model as comparator and count any original true warnings lost through changing that cutoff.

## Scope and reproduction

Run from the repository root in the Experiment 135 environment. Use a new local directory for the intermediate engine data, excluded from publication.

    python experiments/exp136_prepare.py ../exp136_cache_new
    python experiments/exp136.py ../exp136_cache_new
    python experiments/exp136_check.py

The original equipment classifiers use 425 fit engines, with the pre-existing Experiment 134 warning cutoffs based on the 142 development engines. The Experiment 135 sensor detector uses 142 other training-file engines. For this follow-up the development pool is split by engine within panel into 71 for the additional classifier and 71 for the incremental false-alarm budget. Both groups previously contributed to the original warning cutoffs. The official 707 test engines were used in prior studies. This is exploratory replay with simulated corruptions. The equipment endpoint is remaining life at most 30 cycles, not observed physical failure. Counts are repeated decisions across two sensors, three schedules and multiple perturbations.

All rules keep the original decision if positive. On silent inspections they rank possible additional warnings. Baselines rank by original or excluded-sensor margin, maximum, mean, detector-weighted margin, or ordinary learned stacking of both margins. The combined classifier includes both margins, sensor identity, count of other readings within three cycles, time since the last target reading and the continuous sensor detector score. The ablation removes only that last score. The output adds a warning, without requiring the excluded-sensor classifier itself to be positive. This tests protected warning augmentation rather than physical sensor replacement.

Fixed thresholds use the remaining 1% budget on simulated development negatives. If exhausted, no extra warnings are permitted. The separate matched analysis uses test negatives for a descriptive ROC comparison at identical counts, never for deployment. Ties receive common seeded jitter. Paired 95% percentile intervals resample whole engines 10,000 times within panel. Wider intervals apply Bonferroni adjustment for seven contrasts within a setting. They condition on frozen cutoffs, omit threshold estimation uncertainty and cannot certify population superiority.

## What a 1% claim requires

A sensor flag and an equipment warning have different denominators. The sensor detector supplies a continuous score here. No stand-alone 1% sensor guarantee follows. Even an observed equipment rate below 1% cannot guarantee future performance under distribution change. Under independent representative sampling, a fixed decision rule with zero false alarms in 299 independent negative trials has an exact one-sided 95% upper bound of 1 - 0.05^(1/299), just below 1%. This example is not a certification of these data. Repeated cycles are dependent. A prospective check should freeze the model, define a random negative inspection per fresh engine and calculate the exact upper bound using the observed number of false alarms. A per-engine any-alarm limit would be a different endpoint. See [Tong et al. on sample requirements](https://yangfengstat.github.io/assets/pdf/tong2020neyman.pdf).

## Originality

[CAFD](https://www.mdpi.com/1424-8220/21/2/617) already studies context-aware sensor fault diagnosis. [Model-based fault-tolerant measurement](https://www.imeko.info/publications/wc-2000/IMEKO-WC-2000-TC7-P197.pdf) discusses reconstruction after detection. The candidate contribution is measuring the incremental diagnostic value of a sensor discrepancy score when existing warnings are protected and extra alarms are budgeted. These related works were not reimplemented. This focused review does not establish priority. A distinct switching claim would require a direct choice between retaining and excluding a reading, including analysis of genuinely lost warnings and benefits on unseen machines.
