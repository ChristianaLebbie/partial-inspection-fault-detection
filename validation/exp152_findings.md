# Experiment 152 | Protecting first warnings across four fleets

The selected rule reduced first-warning and total warning losses in all four fleets relative to Experiment 151's primary rule. All 120 observed conditions met 1% overall, 31–45 cycles before failure and earlier than 45 cycles. The worst rates were 0.0985%, 0.9254% and 0.1002% respectively. More warnings came at the cost of 1,282 additional false alarms across 15,457,755 negative replay decisions.

| Fleet | First losses 150 | 151 primary | 152 | All true warnings lost 151 | 152 | Worst 31–45 rate |
|---|---:|---:|---:|---:|---:|---:|
| FD001 |86|150|144|4326|4102|0.7353%|
| FD002 |560|724|617|27891|21693|0.9254%|
| FD003 |176|118|116|3613|3425|0.8658%|
| FD004 |379|493|414|19073|15591|0.1740%|
| Total |1201|1485|1291|54903|44811|0.9254%|

First losses refer to the first correct urgent warning under retention per engine, monitored sensor and uncorrupted schedule. Of 3,191 such opportunities, 1,900 remained urgent. Each downgrade counts as a loss. Against retention, the selected rule corrected 37,545 false alarms and 267 missed positives, while losing 44,811 positive decisions and adding 175 false alarms. Counts reflect repeated inspections, not independent failures. Experiment 150 lost 90 fewer first warnings overall but exceeded the limit in eight conditions.

## What changed

We reused Experiment 151's 707 engine histories, corruption simulations and fixed switching additions. The two confirmation scores are the mean log odds of the five original models and the log odds from a specialist trained on source engines. For each score mixture, a trend term optionally adds a multiple of the difference from its causal five-visit exponential average. We evaluated eight mixing weights and four trend coefficients. We calibrated the 1% allowance separately by operating history with the Experiment 151 rule on schedules 0–9. Fleet labels enter development scoring, never prediction. For each operating regime we minimized the worst ratio to Experiment 151's development losses across its two fleets and both loss measures. Mean ratio and name break ties. Both chosen trend coefficients were zero. The specialist weight was 50% after at least ten cycles with no nonzero rounded first setting so far, and 25% otherwise.

| Rule | First lost | All lost | False alarms | Conditions passed |
|---|---:|---:|---:|---:|
| 151 primary, 0.8% calibration |1485|54903|3795|120|
| Equal blend, 1% calibration |1370|49263|4495|120|
| 152 selected |1291|44811|5077|120|
| Alternative routing from earlier results |1258|47937|3917|120|

The alternative uses the equal blend on stable histories and extrapolates the pooled log odds by half their departure from the exponential average otherwise. It lost 33 fewer first warnings and issued 1,160 fewer false alarms but lost 3,126 more true warning decisions overall. No single rule wins every endpoint.

## Paired evidence and contribution

The calibration change accounts for 115 fewer first losses along this comparison path. At the same nominal 1% budget, routing rescued 87 and newly lost eight relative to equal weighting, a net 79 (95% engine bootstrap interval 52–108). FD002 contributed 50 and FD004 contributed 29. The FD001 and FD003 changes relative to 151 primary came from calibration alone. Achieved false-alarm counts differ by 582 between routing and equal weighting.

All 40 remaining schedule checks passed. Against 151 primary, first losses there fell from 481 to 418, including a tie on FD003 at 43. Against the 1% equal blend, the last five schedules gained 24 net (11–38). The checker resamples whole engines 10,000 times within fleet including zero contributions, retaining all paired decisions. Intervals are descriptive, conditional on the chosen rules, without selection or multiplicity adjustment. Both earlier experiments used these schedules and engines. The first 80 cells were used to set thresholds. No independent population guarantee follows.

[Prior aeroengine research](https://ideas.repec.org/a/eee/reensy/v249y2024ics0951832024003119.html) already uses expert mixtures. The candidate contribution is the explicit balance between first and repeated warning losses across fleets under separate degradation-window limits. This experiment changes confirmation, holding switching additions fixed. It cannot demonstrate that switching itself caused the gains. Independent comparison at matched achieved false-alarm rates, including the alternative route and warning delay, remains necessary before claiming originality or superiority.

## Reproduction

Use the [Experiment 151](exp151_findings.md) caches and saved Experiment 150–151 tables. Run from the repository root.

~~~sh
python experiments/exp152.py ../exp151_cache
python experiments/exp152_check.py ../exp151_cache
~~~

CSV rates are fractions. Panel zero denotes pooled paired results. The checker validates 34 rules across 120 conditions each, reconciles counts against retention and reconstructs first warnings directly from the visit cache.
