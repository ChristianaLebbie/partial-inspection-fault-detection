# Experiment 166 | Two-way review of early alarms

Retain Experiment 165 as the reference. Two-way review reduced alarms from 27 to 17 on 772 nonurgent flights (3.50% to 2.20%). At most seven were allowed. It preserved seven of 25 exact first alerts. No tested rule met both targets.

## Four engine investigation

| Unit | Remaining flights at original false alarms | Original alarms | After review | First true warning delay |
|---|---:|---:|---:|---:|
| 68 |31–33|3|2|2|
| 69 |31–37|5|1|0|
| 74 |31–55|17|12|0|
| 75 |32–36|2|0|2|

Units 66 and 72 each acquired one new false alarm. Unit 74 alone exceeded the entire seven-alarm allowance. Its average recent-level and trend scores were both about 0.89 on the original false alarms. Strong companion agreement can occur well before the urgency window. A false urgency call does not establish a malfunctioning sensor.

## What changed

The [protocol](exp166_protocol.md) retains the 45 training, 20 calibration and 25 previously examined DS08 evaluation engines of [Experiment 165](exp165_findings.md). Review an original call or a noncall if either expert's estimated urgency probability reaches 0.25. Each of 815 reviews adds six contemporaneous readings, totaling 4,890. The decision can suppress a call or restore a missed call. It switches diagnostic decisions, without identifying a specific failed sensor. True lifetime is used for labels and evaluation only.

Two boosted models estimate urgency and remaining flights. Convert predicted remaining flights to a score using sigmoid((30 - estimate)/5). Average the two scores and require strict exceedance of a cutoff set on calibration negatives at a 1% budget. Elapsed flight number is available at inspection. Histories contain scheduled observations only.

| Rule | True calls of 775 | False alarms | Exact first retained |
|---|---:|---:|---:|
| Original |582|27|25|
| Veto only |543|15|7|
| Rescue only |596|29|25|
| Two-way |557|17|7|
| Two-way without elapsed flight count |583|18|14|
| Urgency classifier alone |579|19|13|
| Remaining-life score alone |521|16|6|
| Mean of companion scores |622|52|21|
| Minimum of companion scores |617|50|17|

Two-way review cleared 12 alarms and introduced two. It recovered 14 true calls but removed 39. All 25 engines were eventually detected within the urgency window. One was detected a flight earlier, six at the same time and 18 one to six flights later. The earlier detection also preserved its original alert. Removing elapsed flight count preserved seven more first alerts at the cost of one additional false alarm.

## Feasibility and originality

A retrospective score-order check shows that any single cutoff on the frozen two-way score preserving all first alerts would admit at least 64 false alarms. A cutoff allowing seven or fewer retains at most three first alerts. This is specific to this score and review set. It does not prove the task impossible. The cutoff cannot resolve the ranking problem.

Two-way review exposes the cost of reversing an alarm, but the experiment does not establish superiority or publication priority. The stronger contribution is the paired evaluation of corrections, new errors and detection delays at equal inspection cost. These data do not distinguish genuine sensor faults from early degradation. A subsequent study would need verified sensor failures or controlled injections and independent evaluation engines.

## Reproduction

    python experiments/exp166.py ../exp165_verified.pkl
    python experiments/exp166_check.py

Use the verified reduced N-CMAPSS file described in Experiment 165. The checker reconciles all 250 method-engine records with the reference and verifies alert timing. Event summaries include the 27 original false alarms and 25 original first calls.
