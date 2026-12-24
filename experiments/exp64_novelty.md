# Publication assessment — Experiment 64

## Defensible contribution

On AI4I-PMDI, training a router to choose the next group from the first inspection and history improved hidden-fault recall when sensor purchases were redistributed within the same initial group and test fold. A two-stage alarm rule preserved visible recall within a prespecified one-point margin and kept the simultaneous upper bound below one false alarm per 100 healthy records. This is evidence about a specific procedure and benchmark. It does not establish universal superiority.

## Closest work located in a targeted review

- [Lebbie et al., 2026](https://doi.org/10.58970/JSR.1258) studied history and fault visibility on the same benchmark. The proposed extension uses history to decide which group to acquire, and tests whether assignment matters at identical aggregate sensor counts. Disclose reuse of benchmark, labels and prior findings.
- [Chang et al., 2019](https://proceedings.mlr.press/v97/chang19a.html) studied dynamic measurement scheduling for forecasts. Temporal acquisition is established.
- [Optimal test and sensor selection for active fault diagnosis, 2020](https://doi.org/10.1016/j.jprocont.2020.06.007) optimizes diagnostic tests and sensors. Selecting an informative diagnostic measurement is established.
- [Covert et al., 2023](https://proceedings.mlr.press/v202/covert23a.html) learn dynamic feature selection using conditional mutual information. A learned next-feature rule alone is insufficient for a priority claim.
- [Resource-Aware Safety-First Active Sensor Acquisition, 2026](https://doi.org/10.3390/s26165065) uses low-cost screening and conditional high-cost sensing for fault warning. Here each case receives a second visit, and the decision concerns which group to acquire. Do not claim invention of a two-stage sensing architecture or cost savings over conditional acquisition.

The incremental evidence combines initial visibility labels, an allocation control preserving group counts, a history ablation and simultaneous checks on hidden recall, visible retention and false alarms. The search cannot rule out other prior work. No state-of-the-art claim is justified without direct comparisons under equal access to annotations and resources.

## What remains before a stronger claim

1. A separate instrumented cohort must provide machine identifiers, ordered first visits, complete candidate readings or randomized follow-up, and independent fault modes with a defensible map to revealing groups. The NASA engine check has no such map. Synthetic labels derived from the detector cannot validate visibility.
2. Compare a learned information-gain baseline, a cost-sensitive rule and a current-only router. Use matched physical acquisition cost and account for delays. Sensor counts do not measure energy or money.
3. Lock a fresh protocol on untouched units, including sensitivity to removal of the engineered AI4I power, temperature and wear proxies. Reusing the same records across seeds is not a substitute for replication.
4. Report failures of the engine transfer check. Examine calibration across operating regimes on development data only. Any revised threshold requires new test machines.

This is a candidate contribution for review, not confirmation of publication priority or acceptance.
