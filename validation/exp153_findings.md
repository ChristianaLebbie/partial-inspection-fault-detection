# Experiment 153 | What remains when false alarms are matched?

**Decision.** Adaptive confirmation showed a benefit over equal weighting on the existing engines. It did not establish superiority over fixed 25% specialist weighting. Keep the latter as a primary comparator. Do not use the retrospective thresholds for deployment.

## Eligibility

The 707 C-MAPSS test engines were used in Experiments 150–152. The 709 training trajectories and 218 PHM08 complete histories were used earlier. [NASA](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/) withholds PHM08 challenge residual-life labels. The [N-CMAPSS challenge](https://data.phmsociety.org/wp-content/uploads/sites/9/2021/08/2021_Data_Challenge.pdf) supplies within-flight sequences with different operating descriptors. Using it requires a feature and time-scale adaptation. No compatible, previously unused labeled fleet was verified. All tests below reuse the same 707 engines and simulated sensor faults. No independent replication is claimed.

## Exact retrospective matching

For every fleet, schedule and corruption status, hold switching additions fixed. Sweep distinct confirmation thresholds without splitting tied scores. Select the largest shared integer false-alarm count meeting the 1% limits in both negative life windows for all four rules. For each count use the most permissive threshold before the next negative. This uses outcome labels for ROC comparison. Each method had exactly 6,869 false alarms across 15,457,755 negative decisions with identical counts within each of 120 cells. Rates in the two windows were capped separately, not matched separately. The highest near-window rate for the adaptive rule was 0.9901%.

| Rule | First losses / 3191 | All true calls lost | Net first calls saved by adaptive, 95% interval |
|---|---:|---:|---:|
| Adaptive 50% stable, 25% otherwise |544|25411|Reference|
| Fixed 50% specialist |577|26943|33 [10, 60]|
| Fixed 25% specialist |536|25558|−8 [−20, 2]|
| Simple history route from 152 |544|27393|0 [−28, 27]|

Adaptive rescued 51 first warnings and lost 18 against equal weighting. Against fixed 25%, it rescued five and lost 13. Its net gain of 147 repeated true calls against fixed 25% had interval [−241, 572]. These counts are replay decisions, not distinct failures. First refers to the first correct retention warning per engine, sensor and uncorrupted schedule. Intervals use 10,000 within-fleet engine resamples with all decisions for each sampled engine kept together. They condition on the fitted thresholds and previous method selection, without multiplicity adjustment.

## Separate engine-blocked calibration test

Use a seeded five-way split within each fleet. For each fold set thresholds from schedules 0–9 of other engines only and apply them across all 15 schedules for that fold. Earlier model selection used these engines. The achieved rates here differ between rules.

| Adaptive calibration allowance | Conditions passing | Worst near-window rate | First lost | False alarms |
|---|---:|---:|---:|---:|
| 1% |116/120|1.1842%|1298|4994|
| 0.8% |119/120|1.0179%|1461|3867|
| 0.6% |120/120|0.9027%|1534|3637|
| 0.4% |120/120|0.9027%|1727|3038|

The lower allowances were explored after observing failures. The 0.6% option lost 236 more first warnings than the nominal rule. Simple routing at 0.8% passed 120/120 with 1,381 first losses and 3,385 false alarms. It deserves priority in a fresh test. Do not combine the matched comparison and the buffered operating results into one claim.

## Contribution and next evidence

[Expert mixtures in engine prognostics](https://ideas.repec.org/a/eee/reensy/v249y2024ics0951832024003119.html) and [advance warning metrics](https://c3.ndc.nasa.gov/dashlink/static/media/publication/2015_PrognosticsDesign.pdf) have precedents. A defensible candidate is the paired evaluation of warning withdrawal under incomplete inspections, separating first-warning harm from repeated errors and testing whether the conclusion survives a fixed-weight comparator. The switching additions were held fixed, so this analysis cannot attribute the benefit to switching itself.

Before collecting outcomes, freeze the thresholds and feature mapping. Seek separately generated engine trajectories with compatible operating settings, 21 sensor channels and known failure cycles. Screen for duplicate histories. Keep every engine in one partition. Compare fixed 25%, simple routing, adaptive confirmation and retention with the same inspections. Report prospective rates separately from matched ROC results. Use first losses as the primary endpoint and early-warning delay and all missed calls as secondary outcomes. Estimate uncertainty with whole-engine resampling that repeats calibration. A paper can report the limits of adaptive weighting even if the simpler policy wins.

Run python experiments/exp153.py ../exp151_cache then python experiments/exp153_check.py with the existing Experiment 151 caches. CSV rates are fractions. Matching thresholds use strict greater-than. No raw histories are included.
