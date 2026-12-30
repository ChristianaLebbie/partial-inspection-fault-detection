# Experiment 143 | Can a threshold alone resolve the conflict?

## Decision

Do not use the history-based cancellation policy for deployment. The rule met 1% in 17 of 24 schedule and corruption conditions. It lost no true positives on unaltered readings. Under perturbation it recovered 269 positive decisions, cancelled 61 genuine warnings, cleared 612 false alarms and added 50. That is 770 fewer errors under equal costs than retaining the original diagnosis, but the strict protection requirement failed. These repeated simulations use the same 218 engines across 12 schedules. They are not independent field observations.

## Diagnostic test for feasibility

For each schedule, calculate the number of false alarms that must be cleared after adding the three-visit warnings from Experiment 139. The budget is the integer part of 1% of the negative decisions. Rank original warnings by the estimated probability of a true positive. A cutoff removes a low-score prefix. The longest prefix strictly below the lowest-scoring true warning gives the maximum number of false alarms removable with no genuine losses, including ties conservatively.

If the number required exceeds that maximum, no cutoff on this ordering can achieve both goals. The minimum loss is the number of true positives at or below the score of the last false alarm that must be cleared. These two quantities use outcomes only for retrospective diagnosis. They are not inputs to the deployed rule and do not apply to all possible models.

All seven over-budget conditions failed this check. The hardest condition (new, seed 131001, perturbed) had 4,533 original false alarms and 11 additions. Among 367,782 negative decisions the budget was 3,677, requiring removal of 867. Only 37 could be removed before a true warning. Reaching 867 would cost at least 379 genuine positive decisions on this ordering. Those figures assume one pooled threshold. The actual model has five fold-specific thresholds. Allowing separate cutoffs, a dynamic program combines the per-fold costs of clearing increasing numbers of false alarms. Even with outcome knowledge, these five cutoffs could clear only 71 without losses and would lose at least 315 genuine decisions to reach 867. All seven over-budget conditions still fail this more flexible check. The actual calibrated rule removed 45 false alarms and lost six true warnings there.

## Design

Five engine folds follow Experiment 142. For each fold, three other folds of the original schedules train a gradient-boosted classifier on all positive calls of the original model. A fourth fold supplies the minimum score among correct warnings as the withdrawal cutoff. Keep ties. Inputs include the original, excluded and replacement margins, discrepancy, sensor flag score, coverage, age, target identity and rolling companion-based score summaries over 3, 8 and 16 visits. No future observations, remaining life, engine ID or corruption labels enter the classifier. The 30-cycle endpoint is unchanged. This is a retrospective follow-up on previously evaluated data.

## Implications for the paper

Correct-to-incorrect and incorrect-to-correct changes have precedent in [model update regression](https://www.amazon.science/blog/ensuring-that-new-language-processing-models-dont-backslide). [Industrial alarm studies](https://www.sciencedirect.com/science/article/pii/S0959152411001296) consider false and missed alarms together. A narrower contribution worth assessing is the schedule-specific gap between the number of false alarms that must be removed and the number that can be removed before losing a true equipment warning under partial inspection. This connects the direction of a switch to the observed degradation history. No priority or universal guarantee is claimed.

## Reproduce

Run python experiments/exp143.py ../exp138_cache ../exp139_new ../exp140_new ../exp142_new from the project root, then python experiments/exp143_check.py. The checks cross-reference Experiment 142 and verify count identities, not independent replication.

