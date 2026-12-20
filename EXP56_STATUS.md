# Experiment 56 status

Updated: 19 December 2026, 20:27 local time.

**COMPLETE** · SCANIA Component X · 23,550 trucks · 5 outer folds grouped by truck · 3 seeds.

### Final comparison

Experiment 56 trained the six-setting GRU grid (hidden size 64, 128 or 256; learning rate 0.001 or 0.003), selected a GRU setting per outer fold using validation PR-AUC on training trucks, and compared its out-of-fold predictions with the two-expert evidence-gated combiner on the same fleet.

- Evidence-gated combiner: PR-AUC 0.0508.
- Validation-selected GRU: PR-AUC 0.0420.
- Paired difference: +0.0088, 95% bootstrap interval [+0.0056, +0.0118], p = 0.001.
- The combiner won in all 3 seeds.
- The methods were not equivalent at 0.5%, 1% or 2% margins.

### Result files

- `results/exp56_scania_full_vs_tuned.csv` — paired bootstrap and equivalence summary.
- `results/exp56_scores.csv` — per-seed out-of-fold scores.
- `results/exp56_validation.csv` — per-fold validation scores and selected settings.
- Per-setting predictions are under `results/predictions/`.

The run and comparison are complete. Experiment 57, the nested-fit audit of Experiment 52's inner-fold gate and condition-normalisation steps, is prepared but has not been run.
