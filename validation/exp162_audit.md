# Experiment 162 | Individual warning audit before 163

The comparison is 467 versus 464 first warnings. Maximum kept four that the recent-level rule lost. The latter kept one FD004 warning that maximum missed (unit 238, cycle 170, sensor 12, schedule 9, 23 cycles remaining). Recovering three while keeping that FD004 warning would match the count. Matching the count would still leave a different set of protected visits.

## What happened at each missed visit?

All four are intact sensor 7 opportunities. Schedule numbers are zero-based. Delay is time to the next urgent call retained on the same engine, target and schedule. Future calls and remaining life are audit labels only.

| Fleet and unit | Cycle | Schedule | Remaining cycles | Delay | Level score | Trend score |
|---|---:|---:|---:|---:|---:|---:|
| FD001 020 |179|13|21|1|0.301|0.330|
| FD002 103 |175|1|19|4|0.631|0.452|
| FD003 099 |276|2|21|5|0.300|0.888|
| FD003 099 |276|3|21|3|0.350|0.873|

The FD003 entries repeat a single physical visit with different histories. These are delays of one to five cycles. Every case still received an urgent call before the end of its observed history.

## Which readings separate them?

There were only two nonurgent maximum-only visits. FD003 unit 094 at cycle 312 had level 0.482 and trend 0.240. FD001 unit 024 at cycle 175 had level 0.327 and trend 0.830. Each contributed one intact and twelve corrupted replay decisions. Both had 31 cycles remaining, so all 26 count as false alarms under the unchanged 30-cycle definition.

* The FD002 level exceeded both nonurgent levels. The frozen 0.75 level threshold rejected it.
* Both FD003 trend scores exceeded both nonurgent trends. The smaller gap was only about 0.043. The earlier 0.75 trend rule also accepted the FD001 false alarm.
* FD001 unit 020 cleared neither maximum. Both its level and trend were below those of FD001 unit 024. Lowering a common cutoff on either score cannot isolate this case without admitting a false alarm.

The union of the first two observations accounts for three opportunities on two engines. This is a retrospective separation check using evaluation labels, not a validated recovery rule. Two negative visits provide very little information about future false alarms. A cutoff chosen from them would reuse the answers.

## Recommendation for a later test

Freeze the existing 464 calls as the reference on this split. For future evaluation, derive separate level and trend thresholds from out-of-fold calibration disagreements only, allowing for both chances to trigger. Require evidence from more independent nonurgent visits close to the urgency boundary before choosing thresholds. If calibration cannot support a branch, keep it inactive. Evaluate on untouched engines at the same acquisition budget. Report delayed cycles, new false alarms and distinct engines alongside first-warning counts. Keep fleet, schedule identity, future readings and remaining life out of the decision. No new policy was evaluated here.

Run python experiments/exp162_audit.py ../exp151_cache from the repository root. The audit rebuilds existing scores and checks five reference totals. The two CSV files contain benchmark case summaries and retrospective bounds only.

## A simpler competing explanation

The original 95% weighted margin relative to its schedule cutoff also separates three opportunities, this time across three distinct engines. The highest nonurgent margin was -0.05882. FD001 scored -0.05705, FD002 -0.05322 and FD003 schedule 3 -0.04391. FD003 schedule 2 scored -0.15167. Higher values indicate stronger support. The FD001 separation was just 0.00177. This calculation is restricted to remaining maximum-only requests. It does not justify lowering the threshold for all visits.

Together the margin and trend observations cover all four missed opportunities retrospectively. The simpler margin alone therefore deserves a control arm before attributing recovery to degradation trends. Neither these score boundaries nor the combination should be selected on this evaluation split. Report the comparison on new engines with independently determined cutoffs.
