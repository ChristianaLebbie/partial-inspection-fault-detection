# What Experiment 69 can support

## Mechanism

A first alert stops inspection. Only initially negative cases need the second reading. For N healthy calibration records, let B = floor(0.008 N) and let F be the number of first alerts. If F exceeds B the target cannot be met by any rule that preserves those alerts. The implementation checks this feasibility condition. Otherwise the remaining quota is q = B − F. For q smaller than the number of eligible rows, take the (q+1)th largest second score among first negatives. Strict exceedance allows at most q more calibration alerts, even with ties. The combined count is therefore at most B. The first-alert retention property is exact for every input. The count bound applies only to the healthy calibration sample. Repeated measurements on machines are dependent.

With an equal remaining quota, ranking all healthy second scores can only keep or raise the threshold because it includes the eligible subset. Excluding first positives can therefore recover additional detections, but it can also increase false alarms. An independently fitted threshold on the same sample is not a field guarantee. The paired comparison isolates this difference without retraining the detector.

## Literature boundary

- [Chen et al., 2012](https://proceedings.mlr.press/v22/chen12c.html) studied cascades for reducing feature evaluation cost. An early exit is an established idea.
- [Tong, Feng and Li, 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) studied Neyman–Pearson classification and control of type I error. Our empirical order statistic is not their population risk guarantee.
- [Gadgil, Covert and Lee, 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/9682490bedc064aba8aac1ab3f703507-Paper-Conference.pdf) motivate conditional loss-reduction objectives. Experiment 69 inherits tree adaptations of these ideas, with a shared candidate detector and binary training labels on AI4I.
- [Resource-aware active sensor acquisition](https://doi.org/10.3390/s26165065) also combines screening and conditional sensing. Here the follow-up is reserved for first negatives, with its cutoff set by the residual empirical quota.
- [Lebbie et al., 2026](https://doi.org/10.58970/JSR.1258) cover initial visibility and machine history. The present extension evaluates the incremental yield of a second visit conditional on first-alert retention.

The potentially publishable question is how much yield can be recovered at a fixed calibration allowance while preserving each original detection. The pooled comparison tests how much of that change is specifically due to conditioning. The inequality above is an elementary consequence of sorting. Neither it nor a targeted search establishes a first-of-kind algorithm. The evaluation reuses machines seen in development, and the engine analysis reuses earlier predictions. A convincing confirmation would freeze the rule before collection and test untouched machines with modes, onset times, actual sensor costs and independent calibration. Report all failure settings; do not estimate novelty from a count of favourable comparisons.
