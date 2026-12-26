# Experiment 99 — Search for independent FD004 engines

**No new FD004 engines qualified.** All 497 trajectories in the public mirror already appeared in the project. The additional local copies also matched. No new performance test was run. The [Experiment 98](exp98.md) finding stands. The fleet-average gain was positive in both cohorts, but both adjusted intervals allowed a loss.

## Independence audit

The [NASA C-MAPSS catalogue](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data) describes complete training and truncated test trajectories. The NASA archive link returned HTTP 403 during acquisition. We retrieved the [NicolasDeHorta mirror](https://github.com/NicolasDeHorta/CMAPSSData) and screened it against the two FD004 tables already evaluated. We also searched for additional FD004 releases, checked the existing local copy and screened four archives containing raw FD004 tables. This search does not prove that no other data exist.

| Candidate | Complete histories matched | Truncated histories matched | New histories |
|---|---:|---:|---:|
| Public mirror | 249/249 | 248/248 | 0 |
| Local copy | 249/249 | 248/248 | 0 |
| Two C-MAPSS archives, each | 249/249 | 248/248 | 0 |
| Two project archives, each | 249/249 | No test file | 0 |

The bundled readme reverses the split counts. Numerical records give 61,249 training cycles and 41,214 test cycles. After sorting by cycle and removing engine IDs, every candidate trajectory matched an existing trajectory, including settings and readings. The separate sensor-only check matched every row. Remaining-life labels agreed. Counting the copies separately would inflate precision.

[PHM08](exp96.md) was already evaluated and is a separate challenge. [NASA's flight-condition dataset](https://ntrs.nasa.gov/citations/20205001125) is another simulation design. Neither is an additional FD004 population. [NASA's C-MAPSS software listing](https://software.nasa.gov/software/LEW-18315-1) restricts access. No authenticated independent rerun of the six-condition, two-fault simulation was available.

## Planning a new validation

The following are approximate total sizes of entirely new cohorts. They are neither recruitment requirements nor guarantees. We estimated uncertainty by deleting one engine at a time, reproducing the Experiment 98 deletion ranges. For each pilot size n and jackknife standard error SE, the planning approximation is ceil(n × [(2.2414 + 1.2816) × SE / assumed gain]²). It targets 90% marginal power per cohort with two-sided alpha .025 for each of two comparisons against ordinary stacking.

| Follow-up | Observed AP gain | Half that gain | Same gain | Twice that gain |
|---|---:|---:|---:|---:|
| Complete | .001253 | 2,502 | 626 | 157 |
| Truncated | .002421 | 26,638 | 6,660 | 1,665 |

Only 53 of 248 truncated engines entered the fault window. The projection for that cohort is especially sensitive to censoring, prevalence and a few influential engines. The calculation assumes independent engines, similar case mix, fixed models and uncertainty declining with the square root of sample size. It does not account for model selection or retraining. The samples are not interchangeable. Additional complete histories cannot confirm performance under truncated follow-up.

For a confirmatory test, require documented independent simulator runs, distinct engine histories, compatible sensor and regime definitions, documented fault modes and final remaining life for censored trajectories. Freeze deployment models and acquisition schedules before scoring. Report each population separately and require both adjusted lower bounds against ordinary stacking above zero.

## Reproduction

Save the mirror's train_FD004.txt, test_FD004.txt and RUL_FD004.txt in data as exp99_train.txt, exp99_test.txt and exp99_rul.txt respectively. Supply the Experiment 98 inputs. Local optional archives are checked when present. Run python experiments/exp99.py and then python experiments/exp99_plan.py. Raw datasets are excluded from the release.

[Protocol](exp99_protocol.md) · [Audit results](../results/exp99_screen.csv) · [Planning results](../results/exp99_planning.csv) · [Screening](../experiments/exp99.py) · [Planning](../experiments/exp99_plan.py)
