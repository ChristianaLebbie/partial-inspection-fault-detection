# Experiment 89 | Did multiscale history improve 48-step repair detection?

**Reject this detector.** It issued one false alarm and missed every repair case on the official test split. The prior detector recovered 12 cases but exceeded the false-alarm budget. Neither met the joint target.

## Design and isolation

The [protocol](exp89_protocol.md) was committed at d37cb82 and the [model choices and cutoffs](../results/exp89_lock.csv) at 14aaee3 before scoring test outcomes. These are local Git records, not external preregistration. We used [SCANIA Component X](https://researchdata.se/en/catalogue/dataset/2024-34/3) from Kharazian and colleagues, CC BY 4.0. Training (23,550 IDs), validation (5,046) and test (5,045) shared no IDs. The catalogue lists addition of test labels in version 2 and a document change in version 3. We used the project's version 1 train and validation files and version 3 test files. Headers matched. The split is independent by vehicle within one data source.

Using all 105 fields, predict class 1–4 versus 0 at the last supplied readout. This is the same 48-step target as Experiment 88, without early stopping. Rebuilding that full model reproduced 3 true and 45 false alarms on validation at its original cutoff. All five candidates were then calibrated to at most 22 false alarms on 4,910 validation negatives. This changed the old cutoff. Its test results apply to this recalibrated comparator.

New XGBoost arms used four random prefixes per training vehicle (94,200 samples including 2,673 positives). Current uses time and current fields. Trend adds elapsed time and rates over the previous interval. History compares those rates to an earlier window of up to four intervals, with group validity flags, log rate differences and histogram distances. Endpoint decreases or missing endpoints disable the corresponding comparisons. Intermediate resets can still go undetected. The average gives trend and history equal weight. The old arm differs in both sampling and training fleet size, so this is a system comparison.

Validation detections out of 136 were 3 old, 2 current, 3 trend, 3 history and 4 average. The tie rule selected old as comparator. Only the average and old detector entered test inference.

## Independent results

| Detector | Detected / 142 | Sensitivity | False alarms / 4,903 | Rate | 99% upper |
|---|---:|---:|---:|---:|---:|
| Prior full detector |12|8.45%|75|1.530%|1.989%|
| New average |0|0%|1|0.020%|0.135%|

The new detector gained zero and lost twelve detections. The difference was −8.45 percentage points (98% paired percentile bootstrap interval −14.08 to −3.52, 50,000 draws). Exact two-sided McNemar p = 0.000488 favors the prior detector at these operating points. The new sensitivity lower bound was zero. Only the candidate alarm bound passed. No equal-realized-alarm superiority claim is supported.

## Failure analysis and originality

The [fixed score audit](../results/exp89_scores.csv) recovered all alarm totals. The average's 99.5th percentile fell from 0.5102 to 0.3510, below the frozen 0.5085 cutoff. The prior detector moved in the opposite direction, from 0.7822 to 0.8497. We found no duplicate vehicle-time keys. These differences explain the threshold behavior. They do not identify a cause or prove what ranking would achieve at other cutoffs. Do not adjust thresholds using this test set.

[Two-stage LightGBM for Component X](https://file.techscience.com/files/onlinefirst/2025/12.9/TSP_CMC_73492/TSP_CMC_73492.pdf) already models recent trends and missingness. The narrower proposal compared short- and longer-window changes within a truck. The history arm did not beat simple trends on validation. This experiment provides no evidence of a publication-level algorithmic advance. It does document how unstable extreme scores can undermine a fixed alarm policy. Before another external test, use training-only pseudo-fleets to check low-alarm ranking and cutoff stability separately. This official test split is now spent for adaptive development.

## Reproduce

Use Python 3.11, XGBoost, scikit-learn, pandas, NumPy and SciPy. Place training files under data/scania and supply the official validation and test directories. Test SHA-256 values are 60F923051D4BA1BEF4C81166CF9E8CA01DAF3B7A29C73016C6F48A23DCFA0223 (labels) and 81F2709CD339E0FF561F5FD3188D7F431680E32400BD788814880D7759615BA1 (readouts). To replicate in a separate checkout:

```
python experiments/exp89.py VALIDATION_DIR TEST_DIR/models
python experiments/exp89_test.py VALIDATION_DIR TEST_DIR
python experiments/exp89_check.py VALIDATION_DIR TEST_DIR
```

[Counts](../results/exp89_test.csv) · [Paired analysis](../results/exp89_tests.csv). Raw records and fitted trees stay local.
