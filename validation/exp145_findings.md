# Experiment 145 | Selective confirmation before cancelling an equipment warning

## Decision
No tested operating rule met both the 1% equipment false-alarm limit in every condition and zero lost genuine warning decisions. Do not adopt automatic cancellation on these results.

| Decision rule | Conditions at or below 1% | Worst rate | Extra inspections | True decisions lost | First intact warnings lost |
|---|---:|---:|---:|---:|---:|
| Preserve every original warning with 139 additions |21/30|1.2355%|0|0|0|
| Inspect all, protective cutoff (144) |25/30|1.1306%|810384|52|0|
| Selective, joint cutoff |27/30|1.1227%|39828|161|3|
| Same decisions, narrower request rule |27/30|1.1227%|8786|161|3|
| Require both protective cutoffs |24/30|1.1643%|5589|29|0|
| Require both budget cutoffs |29/30|1.0074%|16431|2093|51|
| Screen first, budget cutoff after inspection |29/30|1.0033%|39828|2195|60|
| Inspect all, budget cutoff (144) |30/30|0.9878%|810384|2543|68|

In the primary comparison, the selective rule withdrew 7,129 false alarms and 161 genuine positive decisions, including 76 also correct before injection or on intact histories. Three of 6,522 first true alerts on intact histories were suppressed. The common Experiment 139 rule added 339 correct detections and 61 false alarms. All counts are repeated decisions across 15 schedules, each evaluated with and without simulated sensor corruption, using 218 previously examined PHM08 engines. An equipment fault means at most 30 remaining cycles. No new population or universal guarantee is implied.

## Inspection cost

The first rule requests nine missing companion readings when an original positive has a history score below zero. It cancels only when both the history and confirmatory scores fall below the joint calibration cutoff. This cutoff is the lowest paired maximum among correct calibration alerts, capped at zero. Whenever the history score already meets the cutoff the final decision cannot change. Skipping those requests therefore saves 31,042 of 39,828 simulated inspections (77.94%) without changing any decisions. The narrower rule requires 79,074 extra channel readings. This is a comparison of two implementations of the same rule. It does not mean the rule reproduces the inspect-all baseline's diagnostic performance. Simulations assume immediate availability and no additional sensor failures.

## Limits of hindsight

For an alert with two scores, a monotone cancellation policy that rejects it also rejects all alerts with both scores at least as low. A false alarm cannot safely be removed by such a policy if any true alert lies below it in both coordinates. The per-condition upper bound in exp145_feasibility.csv permits different rejection regions per fold and condition, using the answers. It is not a deployable policy. It allows more flexibility than a single pair of thresholds.


The more realistic bound in exp145_transfer.csv uses one common monotone region across schedules and conditions per fold. Even using the outcomes to construct the most permissive region that protects all true decisions, six conditions exceed 1%. This applies to the two fixed scores, original-alert withdrawals and fixed Experiment 139 additions only. It does not rule out a model using different evidence.

In a separate exploratory follow-up, I learned the region using only correct calibration alerts and required a history score below zero before inspection. On held-out engines it cleared 8,696 false alarms and lost 226 true decisions including three first intact alerts. It met the limit in 28/30 conditions, with a worst rate of 1.0900%. Calibration examples do not cover every future genuine warning.

## Reproduction

Use the five input caches described in Experiment 144. Run in the repository root, choosing a new cache directory for the first command. Exp145_prepare refits the 144 models deterministically and checks the previous protective cutoffs. All confirmation scores are computed offline for evaluation. The selective rules use the second score only after requesting the readings.

    python experiments/exp145_prepare.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new ../exp144_new ../exp145_cache
    python experiments/exp145.py ../exp145_cache
    python experiments/exp145_transfer.py ../exp145_cache
    python experiments/exp145_check.py

The test suite verifies all 144 baseline transitions, equivalence of both selective implementations, and the dominance calculation against direct enumeration on small generated cases. Prior use of the engines means this is exploratory.
