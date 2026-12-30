# Experiment 159 | Which genuine warnings survive confirmation?

The frozen ordered rule beat the primary fixed 25% specialist weight on both planned endpoints with identical observed false alarms. The maximum-margin rule kept more warnings within the same 1% budget. The preferred rule therefore depends on the cost of false alarms.

## Calibration and evaluation

Of 707 previously studied C-MAPSS engines, 423 determined schedule cutoffs and 284 were held out for scoring. Earlier method development used these fleets, so this tests independent calibration on familiar data. Fresh external confirmation remains necessary. See [protocol](exp159_protocol.md) for the split and rule. The ordered rule gives 75% to whichever expert exceeds its own calibration reference by more. Fixed weights always attach to the same expert. All rules use the same candidate inspections.

Urgency means at most 30 cycles remaining. First warnings count the first genuine original warning per engine, target and schedule on intact histories. The 1,427 opportunities and replay totals include repeated observations of individual engines.

| Rule | First warnings kept | True urgent decisions | False alarms | Conditions within 1% |
|---|---:|---:|---:|---:|
| Fixed 25% | 380 | 27,712 | 0 | 120/120 |
| Fixed 50% | 372 | 29,095 | 0 | 120/120 |
| Fixed 75% | 370 | 29,750 | 0 | 120/120 |
| Ordered | 419 | 33,253 | 0 | 120/120 |
| Maximum margin | 467 | 36,627 | 26 | 120/120 |

Ordered retained 39 additional first warnings (95% paired interval 11 to 80) and made 5,541 additional correct urgent decisions (1,792 to 10,197) versus fixed 25%. Gains from FD001 through FD004 were 2, 2, 30 and 5 first warnings and 170, 187, 4,947 and 237 true decisions. FD003 accounts for 89% of the latter. Intervals condition on calibration and resample engines within fleets. They do not account for earlier method selection or establish separate superiority in each fleet.

Ordered detected only 33,253 of 174,945 urgent replays (19.0%). Relative to retaining original calls, it suppressed 45,573 true calls and added 13, losing 1,008 first warnings. Zero false alarms in 6,259,121 negative replays cannot guarantee future performance. The maximum rule traded 26 extra false alarms for 48 more first warnings and 3,374 more true decisions. Its worst near-window rate was 0.730%.

## Robustness and contribution

A retrospective check evaluated 2,556 boundaries and representative weights spanning all fixed convex combinations under the same calibration rule. Separate maxima were 386 first warnings and 29,963 true decisions. Each was attainable with zero false alarms at a different weight. This descriptive comparison carries no simultaneous significance claim.

Across ten overlapping five-fold repetitions, ordered passed every condition, gaining 46 to 83 first warnings and 6,443 to 8,164 true decisions over fixed 25%. False alarm differences ranged from -59 to +196 and were positive in nine repetitions. These runs reuse engines and do not establish equal rates.

[Ordered weighting](https://ieeexplore.ieee.org/abstract/document/87068/authors), [classifier fusion](https://www.cs.ox.ac.uk/vasile.palade/papers/IJCIBSB.pdf) and [time-aware evaluation](https://papers.nips.cc/paper_files/paper/2018/file/8f468c873a32bb0619eaeb2050ba45d1-Paper.pdf) have precedents. The candidate contribution is measuring how confirmation after a proposed sensor switch changes first-warning survival under incomplete inspections while controlling false alarms by schedule. Holding candidates fixed isolates confirmation. It cannot attribute gains to switching alone. Publication priority remains open. A fresh fleet comparison should freeze both ordered and maximum rules before accessing outcomes.

## Reproduction

From the repository root with the Experiment 151 cache available, run

    python experiments/exp159.py ../exp151_cache
    python experiments/exp159_check.py ../exp151_cache

The checker reconstructs the main comparison from cached scores, checks cell denominators and alarm limits, and writes the fixed-weight frontier. Aggregate outputs are in results/exp159_*.csv.
