# Experiment 162 | Does degradation history improve confirmation?

The [planned test](exp162_protocol.md) recovered three first warnings but added 13 false alarms. The strongest observed zero-alarm result came from recent levels alone. It recovered two warnings on FD002, leaving three to match the target count. No tested rule achieved both objectives.

## Equal measurement budget

Reused the 423 calibration and 284 evaluation engines of Experiment 159. Each follow-up strategy requested the same eight unscheduled companion readings on the same 765 simulated requests (6,120 readings). Both suspect sensors were excluded. This holds acquisition count fixed, assuming equal prices and no charge for previously recorded history. It compares how the same inspections are interpreted. It does not compare alternative visit schedules, actual financial costs or processing time.

| Follow-up strategy | First retained / 1,427 | True urgent decisions | False alarms |
|---|---:|---:|---:|
| Frozen 161 extra75 |462|36542|0|
| Two separate votes |463|36435|13|
| Trend classifier alone after tilt950 |465|36596|13|
| Frozen plus trend at 0.50 |466|36659|13|
| Frozen plus trend at 0.75 (primary) |465|36623|13|
| Frozen plus trend at 0.90 |463|36555|0|
| Frozen plus normalized current readings at 0.75 |463|36561|13|
| Frozen plus current and recent levels at 0.75 |464|36587|0|

The maximum-margin reference kept 467, including six warnings missed by extra75, while losing one that extra75 kept. Five is the net gap. The primary rule retained every extra75 warning. Its paired changes were +3 first warnings (95% engine bootstrap interval 0 to 8), +81 true urgent decisions (18 to 170) and +13 false alarms (0 to 39). With one global threshold on this trend score, at most three new first warnings strictly exceeded the highest nonurgent request score. That retrospective bound cannot select a deployment cutoff.

## What the history adds

Use the first 40 training cycles per engine to standardize each channel by rounded operating setting. On official training engines simulate one scheduled group per cycle. For the two groups absent at a request, combine the new readings with exponentially weighted averages of past scheduled observations (span 5) and their difference from slower averages (span 21). Spans count observations, not elapsed cycles. The same-cycle scheduled group is excluded from trend features. Remaining life supplies the training label only (30 cycles or less).

After the planned comparison, refit on identical training rows without the trend difference and then without either history feature. Adding the trend difference to recent levels changed first warnings by +1 (paired interval -3 to 6) and added 13 alarms. The evidence does not establish a benefit from trend features. The recent-level control is exploratory. It still missed 963 original first warnings. The 45 additional urgent calls include repeated replays.

All follow-up rules passed 120/120 original 1% checks and 1,197/1,200 checks in ten overlapping five-fold repeats. The three failures were already present in the frozen reference. Zero observed alarms on the original split does not extend to those repeats. These previously studied engines cannot independently validate model selection.

## Reproduce

    python experiments/exp162.py ../exp151_cache
    python experiments/exp162_check.py

Requires the local C-MAPSS training and external test files used by Experiment 161. Paired results subtract each control from union75. Checks reconcile five prior methods across all splits, verify equal acquisitions and alarm counts, and test history isolation across time and engines.
