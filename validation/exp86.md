# Experiment 86 | Stopping a normal inspection halfway

**Decision.** All four prespecified record-level checks passed against the same full detector on [Wafer](https://www.timeseriesclassification.com/description.php?Dataset=Wafer). The rule reduced the number of samples used by 44.07% and suppressed 17 of 33 false alarms while preserving every previously detected fault. These are simulated sampling savings. The archive contains no monetary costs or evidence that stopping collection is feasible on a production line.

## Design

The [protocol](exp86_protocol.md) was committed locally at 97b5a59 before opening the official test traces. No previous Wafer experiment was found in tracked experiments or validation reports. This is a new benchmark for this project, not an external preregistration. The archive contains single-sensor traces from semiconductor processing. It does not provide tool or lot identifiers for grouped inference. No exact duplicate traces were found among the 7,164 records. This cannot rule out correlated traces or overlap of equipment.

Train two ExtraTrees classifiers on the 1,000 official training records (97 abnormal). Standardize each prefix separately to avoid relying on full-trace location and scale. Five-fold training predictions set both cutoffs. After 76 samples, declare normal only for a score below 0.3325. Otherwise collect the remaining 76 samples and flag a fault at a full score of at least 0.33. This design can suppress alarms but cannot recover faults missed by the full detector. No abnormal test trace stopped early. The eight misses arose at the full stage. The minimum positive training score is sensitive to outliers and is no future guarantee.

## Official test results

| Policy | Mean readings | Detected / 665 | Missed | False alarms / 5,499 | False-alarm rate |
|---|---:|---:|---:|---:|---:|
| Full detector |152|657|8|33|0.600%|
| Early normal decision |85.01|657|8|16|0.291%|
| Full Euclidean 1-NN |152|656|9|19|0.346%|

5,433 of 6,164 records stopped early, saving 412,908 readings. With a constant marginal cost per sample, savings are 66.99 sample costs per trace before any extra screening overhead. If all samples must be collected regardless, this does not establish an acquisition saving. Fixed overhead also reduces the percentage saved. The procedure makes normal decisions earlier and does not accelerate positive warnings.

## Locked tests

One-sided alpha 0.0125 per check controls the four-test family at 5% under independent representative record sampling. Bounds are one-sided 98.75%. Results condition on fitted models.

| Requirement | Result | p |
|---|---|---:|
| Mean reading savings above 10% | Exact lower bound 43.59% | <10⁻³⁰⁰ |
| Fewer false alarms | 17 removed, zero introduced, exact paired test | 0.00000763 |
| Recall loss below 2 percentage points | Both recalls 98.80%, exact upper loss 0.657 points | 0.00000146 |
| False-alarm probability below 1% | Exact upper bound 0.5004% | 5.32 × 10⁻¹⁰ |

The cost test uses the binomial stop probability since each stop saves half a trace. Its raw CSV p-value rounds to zero by numerical underflow. The independent log-space calculation gives log10 p ≈ −2895.42. The alarm test is directional by design because the rule only removes alarms. The recall check guards against suppressing faults. Noninferiority within the chosen margin does not prove exact population equality.

Against 1-NN, eight normal records improved and five worsened. This descriptive comparison does not establish superiority over alternative detectors. [TEASER](https://arxiv.org/abs/1908.03405) already addresses early classification. The narrower evidence here concerns a normal-only exit evaluated jointly for sampling burden, false alarms and loss of detection. No originality or universal advantage is claimed. A next independent test should group by tool or lot, compare established early classifiers and measure actual acquisition and processing costs. This does not validate SCANIA history selection or repair prediction.

## Reproduction

Download the [archive](https://www.timeseriesclassification.com/aeon-toolkit/Wafer.zip) outside Git. From the repository root with Python 3.11, NumPy, pandas, SciPy and scikit-learn run `python experiments/exp86.py PATH_TO_ZIP` and `python experiments/exp86_check.py PATH_TO_ZIP`. The checker separately reconstructs fold scores and test decisions, checks duplicates, and verifies [counts](../results/exp86.csv) and [tests](../results/exp86_tests.csv). It uses the same archive and classifier library, so it checks reproducibility on the same records.
