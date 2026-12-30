# Experiment 156 | How much warning time does pooled confirmation cost?

**Finding.** Calibrating the pooled classifier separately for each known inspection schedule retained 12 of 90 first genuine warnings, up from 10 with a shared cutoff. All 90 intact replays eventually raised an urgent warning. The other 78 were delayed by one to seven flights. Median delay over all 90 fell from four to three flights. A late warning remains a first-warning loss.

## Operational results

| Confirmation | True calls | First losses | Median lag | Maximum lag |
|---|---:|---:|---:|---:|
| Pooled, shared cutoff |15820|80|4|8|
| Pooled, schedule cutoff |16308|78|3|7|
| Fixed 25%, schedule cutoff |16314|77|3|7|
| Adaptive, schedule cutoff |16342|77|3|7|
| Temperature level, schedule cutoff |16145|76|3.5|8|
| Pooled three-flight median, schedule cutoff |15970|79|3|8|

Every listed rule had zero false alarms across 17,490 negative replay decisions. All 30 conditions met 1% overall, at 31–45 flights before failure and above 45. The pooled schedule rule retained 16,308 of 19,530 positive decisions. Compared with the original sensor diagnosis, it cleared 2,997 false alarms and recovered 12 positive decisions but suppressed 1,733 genuine calls. These 12 recoveries across the complete replay and the 12 first warnings preserved on intact histories are distinct counts. On intact histories median delays for engines 11, 14 and 15 were four, three and two flights respectively. Each contributes 30 timing comparisons. These are three engines in total.

## Design and checks

Reuse [Experiment 155](exp155_findings.md) temperature scores and the same engine split, corruption patterns and original candidates. Compare a global cutoff to one cutoff per known schedule calibrated on units 18 and 20, taking the stricter bound across intact and corrupted replays. The corruption label is unavailable at prediction. Each cutoff gates original and added calls together. Also test a trailing three-flight median using only companion scores unaffected by target corruption. Timing is the first urgent call in the final 30 remaining cycles (including zero) minus the first correct retention call, measured in flights per intact engine, schedule and target. The checker reproduces all four unfiltered Experiment 155 controls. No unseen schedule or new engine claim follows.

## Interpretation for the research questions

[Experiment 130](exp130.md) documents both matched fleet contrasts and timing relative to failure. Higher switching in FD003 and FD004 supports a degradation-pattern explanation without identifying fan degradation as the cause. [Experiment 131](exp131.md) tests companion prediction and staged injected bias, drift and intermittent errors. Near-failure sensor alerts on intact readings fell, but drift was harder to detect and the improvement did not extend to all stages. [Experiment 132](exp132.md) measures per-inspection corrections and harms under learned replacement, including an age and availability ablation. [Experiment 133](exp133_findings.md) compares learned exclusion and replacement with simpler policies. Inspection priority is excluded.

Experiment 156 adds a measure of how long correct early warnings are delayed. The pooled method did not beat fixed weighting. The narrow paper question is whether switching adds diagnostic benefit after accounting for the loss of warning time, especially when companion observations are stale. This is an exploratory evaluation on previously examined simulations. Neither field reliability nor methodological originality is established. With only three engines, repeated inspections cannot support a strong superiority claim.

## Reproduction

Use the verified DS02 file and dependencies described in [Experiment 154](exp154_findings.md). Run from the repository root.

~~~sh
python experiments/exp156.py ../exp154_DS02.h5
python experiments/exp156_check.py
~~~
