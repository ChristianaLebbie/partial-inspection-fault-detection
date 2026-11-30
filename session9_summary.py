"""Session 9: GRU-D vs AMA. Run after experiments/exp18_grud.py:
    python session9_summary.py
Compares, per dataset (mean over seeds): XGBoost on current readings only, the best of the five classifiers
on current readings, AMA (XGBoost, last reading + missing flags, no age), the best classifier with AMA, and GRU-D.
"""
from pathlib import Path
import pandas as pd
pd.set_option("display.width", 160)
R = Path("results")
a = pd.concat([pd.read_csv(R / "exp13_model_comparison.csv"), pd.read_csv(R / "exp14_age_ablation.csv")])
g = pd.read_csv(R / "exp18_grud.csv")
for c in ["PR_AUC", "PR_AUC_hidden"]:
    rows = []
    for ds, d in a.groupby("dataset", sort=False):
        if c not in d or d[c].isna().all():
            continue
        m = d.groupby(["features", "model_label"])[c].mean()
        gd = g[g.dataset == ds]
        rows.append({"dataset": ds,
                     "XGBoost, current only": m.get(("current", "XGBoost")),
                     "best model, current only": m.loc["current"].max(),
                     "AMA (XGBoost)": m.get(("AMA_no_age", "XGBoost")),
                     "best model with AMA": m.loc["AMA_no_age"].max(),
                     "GRU-D": gd[c].mean() if len(gd) and c in gd else None,
                     "GRU-D seeds": len(gd)})
    t = pd.DataFrame(rows).set_index("dataset")
    t["AMA (XGBoost) minus GRU-D"] = t["AMA (XGBoost)"] - t["GRU-D"]
    what = "PR-AUC, all faults" if c == "PR_AUC" else "PR-AUC, hidden faults only (AI4I)"
    print(f"\n=== {what} ===\n" + t.round(3).to_string())
print("\nGRU-D training time (minutes per seed, mean):")
print((g.groupby("dataset").seconds.mean() / 60).round(1).to_string())
print("\n(AMA here = current readings + last earlier reading of each sensor, unmeasured left missing, no age;"
      " FD002 normalised within operating condition, as for GRU-D.)")
