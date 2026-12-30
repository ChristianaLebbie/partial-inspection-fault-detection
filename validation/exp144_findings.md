# Experiment 144 | Is a confirmatory inspection worth the extra readings?

No single tested setting met both the 1% equipment false-alarm limit in every condition and zero loss of genuine warnings. The best result for each objective belongs to a different setting.

| Evidence and threshold | Conditions <=1% | Highest rate | Lost positive decisions | First intact warnings lost / 6,522 | False alarms cleared | Net errors avoided |
|---|---:|---:|---:|---:|---:|---:|
| History, protection |24/30|1.1450%|82|0|5507|5703|
| Extra readings, protection |25/30|1.1306%|52|0|6156|6382|
| History, budget |30/30|0.9778%|2824|72|13607|11061|
| Extra readings, budget |30/30|0.9878%|2543|68|13499|11234|

First intact warnings count the earliest original true alert within the diagnostic window per engine, target and schedule without corruption. These are repeated decisions, not separate failures. All versions recovered 339 positives and added 61 false alarms through the same three-visit rule. Net errors avoided counts both mistakes equally and ignores inspection cost. In protection mode, extra readings preserved every original true positive on unaltered histories. Under corruption, 52 were cancelled including 12 also correct before injection. The budget version with extra readings lost 90 positives on unaltered histories and 2,453 under corruption.

## Fair comparisons

On the 24 conditions shared with Experiment 143, protection with extra readings passed 20 rather than 17, cleared 5,033 false alarms rather than 612 and cancelled 48 genuine positives rather than 61. That contrast includes two changes. Isolating the extra readings alone on all 30 conditions, protection improved from 24 to 25 passes and avoided 679 additional errors. The budget setting avoided 173 additional errors. Each acquisition setting required 7,293,456 additional channel readings over 810,384 simulated alarm decisions. Without an acquisition cost or latency estimate, the net practical advantage is unknown.

On the six conditions with newly drawn schedules, protection with extra readings passed five, lost four positives and preserved all 1,306 first intact alerts. The budget setting passed six, but lost 449 positives including 13 first intact alerts. These were new draws on previously studied engines.

## What changed

Experiment 143 used the history of diagnostic model outputs. Here the history arm adds current companion values where observed, short and long exponentially weighted histories (spans 9 and 45 with missing values skipped), their differences, operating settings and current cycle. Only the short mean and its difference from the long mean enter directly. The acquisition arm additionally reads all 13 companion values at the time of an original alarm. Four were already available, so each such decision costs nine extra readings. The experiment assumes the nine are obtainable without delay or additional corruption. It simulates their acquisition from recorded data and never substitutes an uncorrupted value for the suspect sensor. Neither arm uses future cycles or remaining life as prediction inputs. Age is represented by elapsed cycle, not by a percentage of eventual lifetime.

The suspect channel and its history are excluded from new companion features. Existing diagnostic and discrepancy scores from Experiment 143 are retained. Operating-mode references use the original C-MAPSS training engines. Within each engine the companion histories update causally, including the current observation when scheduled. The acquisition arm does not carry extra measurements into later visits. An input missing throughout a training fold is omitted from both fit and prediction for that fold.

## Evaluation

All 218 PHM08 engines were split into five groups. For each held-out group, three groups fit the classifier and one supplies thresholds, using only the original schedules. The time window is remaining life of 0 to 30 cycles inclusive. Three successive agreeing visits can add a warning as in Experiment 139. A separate classifier scores original warnings. Protection mode withdraws only below the lowest calibration score of a genuine warning. Budget mode finds the least restrictive cutoff meeting 0.9% on each original calibration schedule and condition and uses the strictest across them, including added alarms. Neither mode is tuned to held-out scores. A true warning can be lost even when the cutoff retains all true calibration alerts.

The 15 inspection schedules comprise 12 used before and three new schedule and pulse draws on the same engines. Clean and simulated corruption conditions give 30 comparisons. First alerts count the first true original warning on each unaltered engine, schedule and target sensor series. Repeated decisions are dependent. Added readings are simulated acquisition events across replays, not unique physical measurements. A rate below 1% on every observed schedule would still not certify a future population.

## Research positioning

[Active information acquisition for diagnosis](https://web.eecs.umich.edu/~teneket/pubs/ActiveAcquisition-2007.pdf) studies the cost of switching on sensors. [Optimal test and sensor selection](https://www.sciencedirect.com/science/article/abs/pii/S0959152420302419) studies joint selection for fault isolation. The candidate contribution here is testing how much additional evidence can justify withdrawing an existing warning, counting early alerts lost and extra reads alongside false alarms. This is a comparison of two information sets, not a new optimal acquisition algorithm or a replication of those papers. Publication priority is unconfirmed.

## Reproduction

Use Experiment 138, 139, 140 and 142 replay arrays and the original PHM08 and C-MAPSS files. From the repository root run

    python experiments/exp144_prepare.py ../exp144_new
    python experiments/exp144.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new ../exp144_new
    python experiments/exp144_check.py

The checks verify count and rate identities and consistency with Experiment 143 on shared inputs.
