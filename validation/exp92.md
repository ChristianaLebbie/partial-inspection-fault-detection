# Experiment 92 — Does inspection identity matter when risk falls?

The [locked design](exp92_protocol.md) addresses a weakness of temporal averaging. A sudden rise may signal an approaching fault, so averaging could delay it. Let c be current stack log odds, a the ordinary smoothed log odds and b the distinct-group estimate from [Experiment 91](exp91.md). If c ≥ a, return c. Otherwise return max(c, (a+b)/2). The fast-rise control returns max(c,a). All scores use existing readings. AI4I is excluded because its endpoint is instantaneous.

## Results for Chapter 6

Mean AP across three seeds per panel. The last column counts how often shifting the inspection schedule matched or beat the real schedule in a secondary diagnostic.

| Panel | Stack | Plain | Fast rise | Revised | Revised minus stack, adjusted interval | Rotations ≥ real |
|---|---:|---:|---:|---:|---:|---:|
| FD001 | .972117 | .972155 | .972436 | .972407 | [.000076, .000548] | 6/20 |
| FD002 | .967954 | .968081 | .968204 | .968168 | [.000047, .000358] | 20/20 |
| FD003 | .968326 | .967947 | .968584 | .968568 | [−.000010, .000524] | 9/20 |
| FD004 | .953954 | .952851 | .953823 | .953945 | [−.000502, .000363] | 13/20 |
| SCANIA | .037895 | .040056 | .038707 | .038685 | [.000169, .002369] | 0/20 |

The revised rule raised mean AP against ordinary stacking on four panels. Three adjusted intervals excluded zero. FD004 fell by .000008. None of the ten comparisons against plain averaging or fast rise alone excluded zero. The joint success criterion failed. Engine gains were small even where statistically supported. These are ranking results, with no measured change in detection delay or alarm rates.

For each of 2,000 bootstrap draws, equipment was sampled with replacement and the same weights applied to every method and seed within a panel. Percentiles 1/600 and 599/600 adjust for 15 contrasts. Only about three draws lie beyond each tail, so near-zero boundaries are imprecise. The estimates condition on previously examined predictions. The four engine panels belong to one benchmark family.

## What the inspection information adds

After the primary test, we rotated the sequence of inspection labels separately within each machine, holding predictions fixed. Rotation preserves each machine's counts but breaks correspondence with readings. The unshifted scores reproduce all 15 original seed results. The shifted labels are artificial controls, unsuitable for deployment. They do not simulate reacquiring sensors.

On SCANIA, real alignment exceeded the mean of 20 rotations by .000067 AP and beat every rotation. On FD002 every rotation was at least as good. This explains why a comparison against corrupted schedules alone can mislead. Removing the inspection adjustment entirely still yielded .038707 versus .038685 on SCANIA. The diagnostic identifies sensitivity to misalignment without demonstrating an advantage over ignoring labels.

## Originality and decision

[One-sided EWMA monitoring](https://uwaterloo.ca/statistics-and-actuarial-science/sites/default/files/uploads/documents/1999_ewma_fir_jqt.pdf) provides precedent for treating increases and decreases separately. [Robotic machining fault detection](https://www.sciencedirect.com/science/article/pii/S2666351125000300) uses exponential averaging of class probabilities. The narrower contribution tested here is conditioning the response to declining risk on distinct recent inspection groups. The fast-rise control removes exactly that component. It scored higher on four panels. This evidence supports a diagnostic comparison of alignment and averaging, with no basis for a first-use or consistently superior algorithm claim.

Keep the plain smoother as the SCANIA reference. Avoid selecting a winner per dataset and reporting the resulting set as a single method. Fresh equipment predictions generated under a frozen protocol would be required for independent confirmation. Reusing these scores cannot supply that evidence.

## Reproduction

Run python experiments/exp92.py followed by python experiments/exp92_placebo.py with the local Experiment 57 caches and datasets. The scripts check all seed baselines against Experiment 91 and the zero-shift control against Experiment 92.

[Seed AP](../results/exp92_seeds.csv) · [All 15 tests](../results/exp92_tests.csv) · [Schedule controls](../results/exp92_placebo.csv)
