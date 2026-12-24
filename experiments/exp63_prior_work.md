# Experiment 63 — contribution and boundaries

## What is already known

- [Lebbie et al. (2026)](https://doi.org/10.58970/JSR.1258) evaluate the visibility of failures under partial acquisition and the contribution of prior machine readings. Experiment 63 uses that visibility definition to evaluate a decision about the next group.
- [Optimal test and sensor selection for active fault diagnosis (2020)](https://doi.org/10.1016/j.jprocont.2020.06.007) treats active diagnosis through optimization of tests and sensors. The broad concept of choosing a diagnostic test is established.
- [Covert et al. (2023)](https://proceedings.mlr.press/v202/covert23a.html) learn to select features dynamically using conditional mutual information. Dynamic feature selection is established as well.

## Incremental question

Can historical readings steer one extra inspection toward the sensor group that reveals the likely fault, even when the distribution of sensor purchases is held fixed? The classifier targets a revealing group derived from training annotations. At deployment its inputs are restricted to the first group, product type and earlier first inspections. Assessment fixes the visibility label before the second inspection. The matched comparison randomizes which records receive a resource while holding the resource mix fixed within each initial group and outer fold.

The first-only detector has less information than all two-visit policies. Its gap alone cannot demonstrate policy quality. Compare against both the group-count matched control and the strongest fixed policy. The no-history ablation estimates the contribution of historical readings to selection, with the same final classifier. It need not have the same sensor mix.

## Remaining threats to a publication claim

The benchmark is simulated. Failure-mode annotations, known revealing groups and instantaneous remeasurement are strong assumptions. The detector includes physical features related to AI4I fault definitions. Repeated seeds reuse the same records. The group permutation is a retrospective allocation control. An extra group can expose several sensors. A field study would need actual acquisition delays, costs and separate measurements. This review does not settle priority.

For a stronger follow-up, freeze the decision rule before observing a new cohort. Compare against a learned information-gain policy and a cost-aware acquisition baseline using identical training annotations, features, observation budgets and calibration access. Include an ablation without engineered physical features. Evaluate missed visible faults, false alarms and hidden recall jointly, and separately report total sensor cost. Do not reuse the current test folds to tune the acceptance margins.
