# Experiment 135 | Sensor fault detection at equal false-alarm rates

Every matched detector flagged 2,095 of 209,765 unaltered readings (0.9987%). At two standard deviations, the learned detector beat all three controls for both outcomes.

| Matched detector | Gradual drift | Intermittent |
|---|---:|---:|
| Instantaneous |18.41%|61.72%|
| Four-reading history |37.96%|50.39%|
| Recalibrated Experiment 134 union |33.90%|59.10%|
| Learned |50.66%|70.40%|

Against the strongest observed control for each outcome the gains were 12.69 percentage points for drift (paired 95% interval 50,564 to 56,053 extra detections among 419,530 readings) and 8.68 points for intermittent pulses (11,633 to 13,790 extra among 146,302). At one standard deviation both improved, but at four the learned detector captured 98.74% of intermittent pulses versus 99.79% for the union. This is a bounded advantage for simulated sensor faults, not proof of better equipment diagnosis.

With frozen calibration thresholds, false flags fell from 1.7844% for the original union to 1.4235% for learned detection. Moderate drift rose from 41.33% to 53.58% and intermittent detection from 72.53% to 75.05%. The learned detector still exceeded the nominal 1% target. The matched comparison above uses a different operating point.

## Design and limits

Experiment 134 replay, three schedules, sensors m7 and m12, four official C-MAPSS test panels (707 engines). The same engines informed earlier comparisons, so this is exploratory. Raw inputs follow Experiment 134. An expected-reading model uses 425 engines. The 142 former training-file evaluation engines fit a gradient-boosted fault classifier using clean readings and a 10% sample of active artificial corruptions. Another 142 engines set the clean 99th percentiles. No official test engines were used to train or set operational thresholds.

The classifier uses current prediction discrepancies, past discrepancies up to 16 observed readings, changes, local dispersion, settings, prediction, available feature count and elapsed cycles. Remaining life determines simulation bands only. A drift reaches its stated magnitude at the end of each observed band. Intermittent performance counts active pulses only. Counts measure repeated readings, not unique faults.

The instantaneous score uses absolute discrepancy. History4 uses the larger of this and twice the absolute four-reading mean. Legacy accepts either original alarm. Union recalibrates their maximum after division by their respective thresholds. The ROC comparison sets a separate rank cutoff per sensor and schedule using clean test readings for descriptive matching only. The calibration comparison freezes all thresholds before testing. Intervals resample paired engines within panels 5,000 times conditional on thresholds and fitted models. They are exploratory, without multiplicity adjustment or uncertainty in ROC cutoffs.

## Originality assessment

[Prior equipment monitoring research](https://www.cambridge.org/core/journals/ai-edam/article/abs/methodology-for-intelligent-sensor-measurement-validation-fusion-and-fault-detection-for-equipment-monitoring-and-diagnostics/4E871DDCC17E531E43E07813F5314E1D) already combines prediction, measurement validation, history and drift detection. [NASA work on propulsion systems](https://ntrs.nasa.gov/api/citations/19920001799/downloads/19920001799.pdf) describes analytical redundancy and accommodation of sensor faults. Detection alone is insufficient to claim originality. A narrower hypothesis is that a suspect reading should be removed only when the expected diagnostic benefit exceeds the risk of losing an early warning given the remaining readings and their ages. Experiment 135 does not establish that downstream benefit or priority over published methods.

Run python experiments/exp135.py then python experiments/exp135_check.py from the repository root. Verification uses the Experiment 134 aggregate detector file.
