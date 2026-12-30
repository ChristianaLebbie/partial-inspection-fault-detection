# Experiment 149 | Can confirmation preserve more first warnings?

We compared three changes to the Experiment 148 reference. All retain the same candidate warnings and fixed additions from Experiment 139. Each applies one threshold per fold to decide which original warnings remain urgent. A downgrade counts as a lost urgent warning even when an advisory remains.

* Baseline uses the lower of the 30- and 45-cycle scores.
* Smooth uses an exponentially weighted mean of the baseline with span five, reset for each engine.
* Boundary uses a 30-cycle classifier with fourfold training weight for 16–45 cycles remaining and 140 boosting iterations instead of 80. Its effect includes the capacity change.
* Combined smooths the equal average of the raw baseline and boundary scores.

The same 218 PHM08 engines were replayed on 15 schedules with and without simulated sensor errors. Five disjoint engine folds rotate through test and calibration, with three folds for fitting plus 305 source engines. Calibration uses the first three schedules and a 0.8% allowance per negative time band, schedule and corruption status. The maximum required threshold is applied without future life information. Rates below are maxima across conditions. A false alarm is an urgent equipment warning more than 30 cycles before failure.

First losses refer to the first true original warning on uncorrupted visits per engine, schedule and monitored sensor (6,522 opportunities). Counts include repeated decisions, not independent failures. A lower total is a net difference, not a count of individually matched rescues. The same engines informed earlier development. Comparisons are exploratory.


## Verified results

| Method | First lost | All lost | False alarms | Overall max | 31–45 max | Conditions passing both windows |
|---|---:|---:|---:|---:|---:|---:|
| Baseline |2705|107193|2407|0.07823%|0.95039%|30/30|
| Smooth |2898|103911|2092|0.06607%|0.79163%|30/30|
| Boundary |2349|89274|3502|0.09761%|1.16953%|28/30|
| Combined |2743|96804|2608|0.09843%|1.17931%|29/30|
| Boundary 0.6% |2640|106046|2384|0.07151%|0.85679%|30/30|
| Boundary 0.5% |2837|117390|2099|0.06128%|0.73937%|30/30|
| Boundary 0.4% |3046|129177|1453|0.04596%|0.55453%|30/30|

All methods passed 30/30 overall and above 45 cycles. After observing two near-window breaches we explored the final three calibration allowances on the same engines. The 0.6% candidate reduced first losses by 65 (2.40%), all losses by 1,147 and false alarms by 23. Of 15 uncorrupted schedules, ten improved, one tied and four worsened on first losses. The worst individual engine rate was 5.70%. Selection after evaluation precludes independent confirmation.

## What this contributes

[NASA sensor validation](https://ntrs.nasa.gov/citations/19980209658) reconstructs failed measurements. [META-DES](https://arxiv.org/abs/1810.01270) learns classifier competence for individual cases. [Prior C-MAPSS work](https://spectrum.library.concordia.ca/id/eprint/992203/1/Behizadi_MCompSc_S2023.pdf#page=80) also discusses unequal penalties for early and late predictions. Neither weighting nor smoothing alone is a defensible novelty claim.

The candidate contribution is to test the consequences of withdrawing the first genuine urgent warning separately from later repeated warnings, while constraining false alarms in two degradation windows. Smoothing reduced total losses but worsened first losses. This reversal matters for choosing a diagnostic policy. This experiment evaluates the confirmation step with switching additions fixed. It cannot isolate the benefit of switching itself. A publication claim would require a frozen comparison on new engines against no switching, automatic replacement and learned selection at matched achieved false-alarm rates, with engine-level uncertainty and delay to the next warning. No universal guarantee or priority claim follows.

## Reproduction

Use the existing project environment, PHM08 mirror, C-MAPSS source data, Experiment 135 thresholds and five local replay caches. Raw data and caches are excluded. Run from the repository root.

~~~sh
python experiments/exp149.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new ../exp144_new
python experiments/exp149.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new ../exp144_new --followup
python experiments/exp149_check.py
~~~

