# Experiment 139 | Can persistent evidence protect equipment warnings?

The prespecified rule passed the observed 1% limit on the original schedules but failed under rescheduling. Do not claim a guarantee. Keep the 30-cycle endpoint. No existing warning was cancelled in any replay.

## What the rule uses

Keep the original alarm. If the original is silent and the Experiment 135 detector flags the sensor, require agreement between the omitted-sensor classifier and the classifier using the predicted replacement at three consecutive visits to the same sensor within 12 cycles. Both must warn at all three. This is a proxy for persistent degradation. It does not infer true remaining life or prove the sensor has failed. Only current and past available information is used. Both alternative scores were verified invariant across target perturbations at each visit.

## Results

| Evaluation | Original FP | Protected FP / negative decisions | Rate | Recovered positives | Engines helped |
|---|---:|---:|---:|---:|---:|
| Complete, corrupted |11016|11017 / 1104450|0.9975%|63|21|
| Complete, unaltered |625|625 / 78359|0.7976%|0|0|
| New schedules, corrupted |11425|11434 / 1102452|1.0371%|53|14|
| New schedules, unaltered |651|651 / 78180|0.8327%|0|0|
| Negative prefixes, corrupted |607|607 / 652836|0.0930%|0|0|
| Negative prefixes, unaltered |35|35 / 46301|0.0756%|0|0|

The original schedules had 28 false alarms to spare. The three-visit rule added one. Immediate agreement recovered 480 decisions but added 215 false alarms. Requiring three visits retained only 63 recoveries, an absolute sensitivity increase of 0.033 percentage points over retention. There were still 50,385 missed positive decisions. Counts repeat engines and perturbations. Negative prefixes cannot measure recovery.

The new schedules change the inspection draws and intermittent pulse draws on the same 218 PHM08 engines. They are not fresh equipment. Only 11,024 false alarms were permissible. The original rule already produced 11,425. Any rule that keeps every alarm must have at least this many false alarms. A rule preserving only genuine alarms could in principle do better, but genuine status is unknown at decision time. The protected rule needed 410 fewer false alarms to pass. Exact one-sided 95% upper bounds using one negative draw per engine were 4.15% and 2.16% on the two corrupted replays. Those sampled checks cannot certify a future 1% limit.

## Post hoc safety check

We separately simulated suppressing an original alarm if a sensor was flagged and both alternatives had remained below threshold over the same three visits. This cleared 2,084 false alarms on new corrupted schedules but cancelled 1,985 true positive decisions, including 230 that were also correct before injection. It even lost three true warnings on unaltered readings. A one-unit margin cleared only 135 and lost 115. Larger tested margins cleared none. No suppression rule was adopted.

## Research contribution and limits

[NASA's aircraft engine fault diagnosis study](https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20030067984.pdf) jointly considers sensor and component faults through multiple models. Our potential contribution is quantifying the asymmetric cost of adding versus withdrawing a warning when inspections are incomplete. Agreement across visits helps ration extra alerts but is insufficient evidence for cancelling an alert. These analyses do not establish methodological priority or superiority over published systems. A fair prospective test should freeze the initial diagnostic thresholds on separate engines under varied schedules and track lost first warnings as well as total decisions. Lowering the baseline alarm rate may itself lose warnings and must be compared to the original policy.

## Reproduction

Use the Experiment 138 environment and complete and prefix arrays from that protocol. The new replay changes external schedule and pulse seeds only. Experiment 135 supplies the detector thresholds. Run from repository root with a new cache directory.

    python experiments/exp139_prepare.py ../exp139_new
    python experiments/exp139.py ../exp138_cache ../exp138_prefix ../exp139_new
    python experiments/exp139_check.py
    python experiments/exp139_shadow.py ../exp138_cache ../exp139_new
