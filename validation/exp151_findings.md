# Experiment 151 | Early warnings under fleet-specific false-alarm limits

The primary rule met the 1% target in 120/120 observed conditions. It protected more first warnings on FD003 but fewer across the four fleets. Do not replace the earlier rule on the strength of the pass count alone.

## Main comparison

| Rule | Conditions passing | Worst rate 31–45 cycles | FD003 first losses / 336 | All first losses / 3191 | All lost true calls | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Experiment 150 |112|1.4286%|176|1201|44121|5790|
| Recalibrated original, 0.8% |120|0.7353%|206|1517|59460|4251|
| Primary blend, 0.8% |120|0.7353%|118|1485|54903|3795|
| Blend, 1% sensitivity check |120|0.9254%|116|1370|49263|4495|
| Exploratory trend blend, 1% |120|0.9542%|126|1333|55425|3321|

The primary model equally averages the mean log odds of five confirmation models and the log odds from a specialist chosen by observable operating history. The maximum overall and above-45-cycle rates were 0.0802% and 0.0815%. Calibration used schedules 0–9 (80 cells). The primary rule passed 40/40 further schedule checks. Those five schedules were already used in Experiment 150 and replay the same 707 engines. Repeated schedules and simulated faults are not independent engines. No guarantee extends to new equipment.

| Fleet | Original first losses | Primary first losses | Last five schedules, original to primary |
|---|---:|---:|---:|
| FD001 |86|150|22 to 43|
| FD002 |560|724|187 to 231|
| FD003 |176|118|57 to 43|
| FD004 |379|493|125 to 164|

First means the first correct urgent warning from retaining the original reading for each engine, sensor and uncorrupted schedule. All downgrades count as losses. The FD003 reduction of 58 (33.0%) was outweighed by 342 additional losses elsewhere. Across the last five schedules, first losses rose from 391 to 481. Against retention, the primary rule cleared 38,827 false alarms and recovered 267 genuine calls, while losing 54,903 true calls and adding 175 false alarms. These are inspection decisions. No delay or advisory benefit is inferred.

## Contribution and limits

The recalibrated original already passed all 120 conditions. Thus the pass count alone cannot be credited to the blend. At the same nominal 0.8% budget, blending reduced first losses by 32 and false alarms by 456 compared with recalibration alone. Achieved rates differed. The switching additions were fixed throughout. [NASA propulsion research](https://ntrs.nasa.gov/api/citations/19920001799/downloads/19920001799.pdf) already addresses sensor accommodation. The candidate contribution is quantifying the harm of withdrawing a first warning separately by operating history under constrained false alarms. This is evidence of a trade-off, not proof of methodological priority or consistent superiority.

After the main analysis, we tested 12 history variants using an exponential average of current and previous observed scores with span five per engine and target. The trend variant adds half the difference between the current blended score and its moving average. Its first losses were the lowest among passing variants, but it lost more total true calls than the primary method. This comparison used all outcomes for review. No tested passing rule improved first losses across the combined fleets relative to 150.

## Reproduction

Use the Experiment 150 inputs and thresholds. From the repository root run the following. Local visit caches stay outside Git.

~~~sh
python experiments/exp151_prepare.py ../exp151_cache
python experiments/exp151_source.py ../exp151_cache
python experiments/exp151.py ../exp151_cache
python experiments/exp151_history.py ../exp151_cache
python experiments/exp151_check.py
~~~

See [analysis plan](exp151_protocol.md). CSV rates are fractions. The replay checks all 13 count fields against Experiment 150 in every cell. The separate checker verifies the error accounting and exact integer limits for all 31 rules.
