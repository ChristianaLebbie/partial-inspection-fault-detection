# Chapter 6 | Scope of the research contribution

The candidate contribution is a rule for ranking faults under partial inspection when a sensor relationship learned on the source changes direction. It keeps track of sensor revisits, routes unusual readings to a reduced sensor set, and limits how far competing scores can rise relative to those fallback readings. The experiments ask two distinct questions. Does this improve the ordering of fault-window observations? Does it work when different sensor groups are available?

## Focused prior-work comparison

| Related work | Established method | What the thesis should distinguish |
|---|---|---|
| [Che et al., recurrent networks with missing values](https://arxiv.org/abs/1606.01865) | Observation masks and elapsed time are inputs to a recurrent model. | The thesis can test the ranking contribution of sensor revisit features beyond an existing sequence expert. |
| [Coursey et al., Enhancing Prognostics with Self-Supervised Imputation](https://dx-2023.sai.tugraz.at/DX23_Coursey_et_al.pdf) | Reconstructing missing values for prognostics. | Here the observed group and its history affect the final ranking rule. |
| [Tang, partial sensor failure in turbofan engines](https://doi.org/10.1371/journal.pone.0347312) and [correction](https://doi.org/10.1371/journal.pone.0357561) | Generative regression addresses damaged sensors in remaining-life prediction. | Scheduled group acquisition is a different observation process. The outcome here is membership in a 30-cycle fault window. |
| [Turbofan stacking preprint](https://arxiv.org/abs/2608.27940) | Combining heterogeneous learners for remaining-life prediction. | The matched ordinary stack makes the incremental ranking change measurable. Stacking alone is established. |

The studies differ in targets and available information. Comparing their reported errors directly with average precision would be misleading. This review does not show that the exact rule was first proposed here or that it outperforms those published systems. A defensible submission can identify and evaluate a specific contribution without claiming priority.

## Mechanism and limits

For a nonfallback reading with original score s, the revised score is s + d − 2 with d at most 2. For a fallback reading the score stays fixed. The new nonfallback score cannot exceed s. Consequently, it cannot move from below a fallback reading to above it. This property concerns that particular ranking change. It does not guarantee that the fallback decision is correct or that average precision increases.

[Experiment 107](exp107.md) includes the offset removal comparison. On the primary truncated FD003 schedules, the score without the offset achieved .758278 AP and the protected score achieved .817737. The offset had no effect on FD001, where the fallback did not activate. This explains why the FD003 repair alone does not resolve FD001 test uncertainty. [Experiment 96](exp96.md) evaluated a predecessor on PHM08. Its evidence should not be attributed to the final revised algorithm.

The strongest next independent evaluation would lock one rule before examining new engines, test it against matched controls for each individual component, and report performance on all predetermined populations. Reusing the present histories with more masks can quantify sensitivity to partial inspection but does not supply new equipment.
