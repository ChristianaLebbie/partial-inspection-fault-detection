"""Session 6: does AMA history help whatever the classifier? (reads results/exp13_model_comparison.csv)

Run from the project folder after experiments/exp13_model_comparison.py:
    python session6_summary.py
For each dataset and model: PR-AUC with current readings only, with AMA, and the gain.
On AI4I-PMDI also the PR-AUC on hidden faults only (faults whose cause the inspection did not measure).
"""
import pandas as pd

pd.set_option("display.width", 140)
d = pd.read_csv("results/exp13_model_comparison.csv")
order = ["Logistic regression", "Random forest", "Histogram gradient boosting", "Neural network (MLP)", "XGBoost"]
for ds, g in d.groupby("dataset", sort=False):
    cols = ["PR_AUC"] + (["PR_AUC_hidden"] if "PR_AUC_hidden" in g and g["PR_AUC_hidden"].notna().any() else [])
    for c in cols:
        t = g.pivot_table(index="model_label", columns="features", values=c).reindex(order)[["current", "AMA"]]
        t["gain"] = t["AMA"] - t["current"]
        what = "PR-AUC, all faults" if c == "PR_AUC" else "PR-AUC, hidden faults only"
        print(f"\n=== {ds}: {what} (mean of {g.seed.nunique()} seeds) ===")
        print(t.round(3).to_string())
