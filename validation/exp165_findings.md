# Experiment 165 | Transfer to previously unused N-CMAPSS engines

The adapted system preserved the first true maximum-rule call on all 25 evaluation engines. It detected 582 of 775 urgent flights (75.1%) and raised 27 alarms on 772 nonurgent flights (3.50%). The 1% limit failed. No disagreement requested a follow-up, so the agreement step received no direct validation.

## Data and independence

The [reduced N-CMAPSS archive](https://github.com/alovberg/tiny-N-CMAPSS) samples every hundredth second and reduces numerical precision. Its [preparation notebook](https://github.com/alovberg/tiny-N-CMAPSS/blob/main/tiny-ncmapss.ipynb) assigns consecutive unit IDs and omits DS02, the subset previously studied here. See the [original simulation paper](https://www.mdpi.com/2306-5729/6/1/5). These are simulated engines. DS08a and DS08c are parts of DS08, not independent field studies.

The downloaded file matched GitHub blob f133f9879ccdffb7580c4665a81cf9319082d21c. All 90 histories showed consistent remaining life per flight ending at zero. Of 6,825 flights, 1,547 belonged to the 25 evaluation engines. See [protocol](exp165_protocol.md) for the disjoint training, calibration and test cohorts. The threshold of 30 remaining flights includes the final flight at zero. It is an adaptation of the original cycle definition.

## What transferred

Operating conditions were used to regress out sensor variation on training flights. Alternate two groups by flight, withholding T24 and P24 as potential suspect channels. Simulate availability by masking flight-mean residuals. Fit pooled and group-specific logistic classifiers and use recent levels and changes from slower averages. The maximum, ordered, 95% extension and nested 20-partition calibration logic follow Experiment 164. Unlike the original, this tests one schedule with refitted models, no injected sensor corruption and no original suspect-sensor calls. First means the first true call under the maximum-margin reference. It cannot establish whether removing a suspected sensor caused a missed diagnosis.

Neither calibration nor evaluation produced maximum calls declined by the 95% extension. The subsequent methods defaulted to that extension. All 27 false alarms were in DS08a (27/529, 5.10%). Units 68, 69, 74 and 75 contributed 3, 5, 17 and 2 respectively. DS08c recorded 0/243. A rule that only adds calls cannot clear these false alarms.

## Published alternatives and originality

[Kittler et al., On Combining Classifiers](https://cmp.felk.cvut.cz/~matas/papers/kittler-pami98.pdf) describe sum, product, maximum and minimum rules. We implemented these score combinations with the same fitted experts, using the mean for scaled sum and normalized binary product. Each direct control used the largest nonurgent calibration score as its cutoff. These are rule-level adaptations, not reproductions of a full sensor-switching system.

| Secondary comparison with zero extra readings | True urgent | False alarms | First retained |
|---|---:|---:|---:|
| Adapted 164 and simpler maximum-margin reference |582|27|25|
| Direct maximum |581|27|25|
| Direct mean |580|27|24|
| Direct minimum |579|27|24|
| Direct product |580|27|24|

The one-flight advantage over direct maximum gives no convincing evidence of superiority. Engine-level two-sided sign tests in the paired CSV exclude ties and are descriptive. The simpler internal reference matched every decision.

Because the scheduled follow-up was inactive, a separate exploratory comparison required confirmation on every one of 609 maximum calls (3,654 extra readings each strategy). Scores used all nonurgent calibration flights to set cutoffs. The minimum of level and trend retained 530 true calls and five first warnings with 18 false alarms. Trend alone retained 538 true calls and five first warnings with 18 false alarms. Recent levels retained 534 and eight respectively with 18 false alarms. Current readings alone cut alarms to eight but lost 217 true calls. No option met 1% (at most seven). See the forced CSV for all results.

Agreement via the lower score is already minimum fusion. The evidence supports studying the cost of suppressing early warnings under incomplete inspections. It does not establish methodological originality. A fair next test needs actual sensor corruption, informative disagreements and an independently evaluated way to reconsider already accepted alarms. Treat DS08 as previously examined from now on.

## Reproduction

Download [train_df.pkl](https://raw.githubusercontent.com/alovberg/tiny-N-CMAPSS/main/data/train_df.pkl) outside the repository. The script verifies the file and reads numeric buffers without deserializing executable objects.

    python experiments/exp165.py ../exp165_verified.pkl
    python experiments/exp165_check.py

Only analysis code and summary counts are included. No raw sensor traces are redistributed.
