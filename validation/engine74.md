# Engine 74 | Before Experiment 171

Run python experiments/engine74.py PATH_TO_VERIFIED_DS08 from the repository. This uses the frozen Experiment 170 pipeline and returns before writing its outputs. No new decision rule was fitted. These are previously examined engines.

## What happened

The original detector made 27 false alarms on 772 nonurgent flights, 17 on unit 74 and 10 elsewhere. Even perfect suppression on this engine alone would leave 1.30%. The matched rule made 19, including 15 consecutive alarms on 74 at flights 50–64 (45 to 31 flights remaining). Flight 65 starts the urgent window. The rule kept 11/25 first warnings. Removing 12 alarms on 74 would bring that rule to seven but would leave 14 first warnings missing.

The matched score rose from about 0.4 at flight 50 to 6.5 at 64 and 7.7 at 65, with fluctuations. Eleven premature scores exceeded every other engine's first-warning score. Both original models also rose. This is consistent with early degradation being treated as imminent failure. It does not identify a defective sensor. Eighteen test first scores were below the minimum among calibration engines' original genuine first calls. Raising the threshold would penalize weaker genuine signals.

## How far could existing evidence go?

For each score, count original false calls at or above the weakest first warning. Relative means subtracting the first ten flights' average. Changes compare the same inspection phase across 2, 6 or 10 flights. Close match is negative mean neighbor distance. The matched relative comparison is redundant because early matched features have no mature history.

For joint rows count a false call if it equals or exceeds a genuine first call on every included dimension. A shared rule that can only increase its decision as each score rises must accept it to keep that first call. Joint 2 uses matched level and two-flight pooled change. Joint 4 adds two-flight specialist and matched changes. Joint 16 uses all individual rows. These are optimistic retrospective lower bounds using outcome labels, never deployable thresholds.

Two-flight pooled change alone forces 16 alarms. Joint 16 forces nine (six on 74, three elsewhere), or 1.17%, above seven allowed. This restriction applies only to this score family and decision direction. It is not evidence that every method fails.

## Proposed next test

Estimate time to failure from longer within-engine trajectories on training engines, distinguishing gradual onset from acceleration. Compare the forecast against the existing scores, with thresholds set on calibration engines only. Check whether at least two forced negatives can be distinguished without delaying any first call. Count all flight errors, including lost later urgent calls, and verify on untouched engines before claiming generalization. Do not use engine identity, true remaining life or a hard-coded flight cutoff at inference.
