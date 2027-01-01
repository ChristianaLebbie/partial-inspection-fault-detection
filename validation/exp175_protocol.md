# 175 | Individual trajectories and uncertainty

Exploratory DS08 replay. Keep 173 current candidates and the 174 strict escalation comparison. Base models 1–45, remaining life regressors 46–55, cutoffs 56–65, evaluation 66–90. Compare current scheduled logits plus phase against adding same-phase least squares slopes over up to 7 and 13 visits, slope difference, departure from the first five available same-phase scores and flights elapsed. Use only past and present data. Slopes measure model evidence change per flight, not physical wear.

Estimate conditional remaining-life quantiles 0.1, 0.5 and 0.9 by gradient boosting (150 stages, rate .04, depth 2, minimum leaf 12, seed 175), sort predictions to correct crossing. Primary rule escalates candidates when the trajectory upper quantile is strictly below the smallest remaining-life forecast among premature calibration candidates. Compare with median forecasts and no-trajectory controls. This conservative cutoff targets zero calibration errors. Report empirical interval coverage and width, no guaranteed confidence. Compare rates alone with age omitted to separate elapsed time effects.

Require at most seven premature urgent calls per 772 AND all 25 reference firsts still urgent at their original flight. Report delays, missed engines, net and paired urgent changes, and threshold feasibility. No test selection.
