# Engine 74 | Additional readings before Experiment 176

No tested confirmation met both objectives on the previously studied DS08 engines. The extra channels were separate from current scheduled diagnostic inputs. They share operating conditions and equipment, so statistical independence is not assumed. Opposite channels may previously have been observed. No sensor damage was injected.

## Thresholds set on engines 46–65

Each confirmation reviews the original 609 alerts (582 urgent and 27 premature). Budget cutoffs allow nine high scores among 989 nonurgent calibration flights before gating. Only the budget policies are shown below. The relaxed policies in the summary aim to keep all 20 calibration first calls and may exceed that budget.

| Confirmation | False urgent / 772 | On 74 | First urgent kept / 25 | Urgent hits / 775 |
|---|---:|---:|---:|---:|
| Original | 27 | 17 | 25 | 582 |
| T24 and P24 | 19 | 16 | 15 | 482 |
| T24 | 3 | 3 | 4 | 286 |
| P24 | 0 | 0 | 1 | 13 |
| Other six scheduled elsewhere | 9 | 7 | 3 | 444 |
| All eight | 11 | 9 | 8 | 491 |

T24 retained unit 74's first urgent call at flight 65. All three remaining false calls were on 74. P24 suppressed almost every genuine call. Relaxing the pair cutoff retained all 25 first calls but cleared zero false calls. The pair needs two sensor channels throughout each reviewed flight, including within-flight variation, not two isolated samples.

## Can combining the five scores bridge the gap?

Suppose higher scores can only increase urgency under a shared rule. A premature flight scoring at least as high as a genuine first on every score must then also trigger if that first is kept. This forces 23 false calls (2.98%) to keep all firsts. Fifteen are on 74 at flights 40, 50–60 and 62–64. Eight are elsewhere, already above the seven allowed even if 74 were perfectly separated.

Conversely, at most 17 firsts fit seven false calls for this family. This is a retrospective ceiling using known labels, not a trained result. It does not exclude other evidence or interactions where higher readings can reverse a decision. Another reweighting of these five scores with nonnegative weights cannot close the gap. Before a new run, look for a physical reason why the same score means different urgency, and test on held-out engines. Never exempt unit 74 by ID.

Run python experiments/sensor74.py PATH_TO_VERIFIED_DS08 with the archive described in exp165_findings.md. Then run python experiments/sensor74_check.py to verify the joint result independently by enumerating affordable negative subsets from the 52-row trace. The trace includes only original premature calls and first urgent calls. No new equipment claim.
