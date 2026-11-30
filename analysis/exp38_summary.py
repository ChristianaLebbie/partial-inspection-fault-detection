"""Pool all exp38 splits: per-split differences of the proportional evidence-aware policy against each baseline
schedule (same input), sign test across splits, t-interval of the mean difference, per-fault-type recall."""
import glob
import numpy as np
import pandas as pd
from scipy import stats

d = pd.concat([pd.read_csv(f) for f in glob.glob("results/exp38_adaptive_inspection*.csv") if "bootstrap" not in f])
d = d.drop_duplicates(["seed", "schedule", "input"], keep="last")
print("splits:", d.seed.nunique())
cols = ["PR_AUC", "recall", "FA_per100", "recall_HDF", "recall_PWF", "recall_OSF", "recall_TWF"]
print(d.groupby(["input", "schedule"])[cols].mean().round(3).to_string())
POL = "evidence-aware (proportional)"
for inp in ["ev_gate", "AMA", "current"]:
    for metric in ["PR_AUC", "recall"]:
        p = d[d.input == inp].pivot(index="seed", columns="schedule", values=metric)
        for base in ["round robin", "realistic (thesis)", "random"]:
            x = (p[POL] - p[base]).dropna().values; n = len(x)
            t = stats.t.interval(0.95, n - 1, loc=x.mean(), scale=stats.sem(x))
            sign_p = stats.binomtest(int((x > 0).sum()), n, 0.5).pvalue
            print(f"{inp:8s} {metric:7s} {POL} - {base:20s} mean {x.mean():+.4f}  95% CI [{t[0]:+.4f}, {t[1]:+.4f}]  "
                  f"wins {int((x > 0).sum())}/{n}  sign p={sign_p:.4f}  t-test p={stats.ttest_1samp(x, 0).pvalue:.4f}")
