# Experiment 62 proposal — when does history justify changing an alarm?

## Evidence motivating the design

In the ten AI4I runs of Experiment 61, equalising the false alarm rate retrospectively at 1 per 100 healthy records leaves protected minus stack at −8.31 percentage points for hidden recall and +4.98 for visible recall. The protected rule never maximises mean weighted detections among the six rules at budgets 0.5, 1 and 1.5 for any nonnegative visible-to-hidden miss cost ratio.

At budget 1, history leads below a ratio of 0.893, stacking from 0.893 to 2.902, the Experiment 60 mixture from 2.902 to 15.586 and current-only above 15.586. Adjacent rules tie at boundaries. These estimates use expected counts, exclude 19 faults without visibility labels per run and assign no real-world costs. They are descriptive. The cutoffs use test labels and fractional interpolation at ties. Never transfer them to a deployed system. Reproduce with experiments/exp61_equal_budget.py using local prediction files.

## Candidate contribution and falsification

Test whether the observed time since the last inspection predicts which expert recovers missed faults at an acceptable cost in newly missed faults. Compare a logistic stack of current and history logits with the same stack plus interactions between their disagreement and log(1 + age) for each unmeasured sensor. Include age main effects and a never-observed indicator. Fit a main-effects-only ablation and a shuffled-age control. Use only observations available before the alarm. Keep visibility labels for evaluation only.

The candidate contribution is the measured link between information age and the exchange of hidden and visible errors under partial inspection. Threshold control itself is established work (Tong et al., https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/). Compare against prior missing-sensor fusion (https://doi.org/10.1016/j.aei.2025.103595) and review time-aware missing-data models before asserting originality.

## Validation before any claim

1. Use AI4I for development only. Repeat under random and rotating schedules assigned without fault labels. The previous realistic schedule changes assignment for faulty records. Check whether the effect survives that change.
2. Split by machine before preprocessing. Fit models on training machines using grouped out-of-fold expert scores. Lock the rule and calibrate each threshold on separate healthy calibration machines at one false alarm per 100. Freeze thresholds before evaluation. Report realised rates and all violations.
3. Compare against plain stacking, current, history, fixed sensor history, the Experiment 60 mixture and the protected rule. Match splits, schedules and budgets. Count faults rescued and lost by visibility, age and inspection group. Report unknown modes separately and include them in overall recall.
4. Primary gate on each independent cohort requires a positive lower confidence bound for hidden recall gain over both plain stacking and fixed history, visible recall within one percentage point of current-only or better, and at most one false alarm per 100 healthy records. Use paired machine resampling shared across methods and seeds with simultaneous bounds across cohorts and primary contrasts. Do not count seeds as independent cohorts.
5. Before confirmation, identify untouched machines with defensible visibility labels, check event counts and precision, and register the final protocol. Reusing AI4I seeds or assigning arbitrary visibility labels to SCANIA cannot establish replication. Report failures even if an exploratory cost ratio favours the method.
