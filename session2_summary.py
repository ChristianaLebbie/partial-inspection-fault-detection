"""Session 2: summarise experiment 1 (history vs LOCF and trend methods on AI4I-PMDI).

Run from the project folder after experiments/exp1_history_methods.py:
    python session2_summary.py
Prints the mean over the 5 seeds for each scenario and method.
  PR_AUC          overall ability to rank faults above normal records (higher is better)
  recall_hidden   share of HIDDEN faults caught (the inspection could not see the cause)
  recall_visible  share of VISIBLE faults caught (the inspection measured the cause)
"""
import pandas as pd

d = pd.read_csv("results/exp1_ai4i_methods.csv")
cols = ["PR_AUC", "recall_hidden", "recall_visible"]
order = {"S0": 0, "S1": 1, "S2": 2, "REF": 3}
t = d.groupby(["scenario", "method"])[cols].mean().round(3).reset_index()
t["n_seeds"] = d.groupby(["scenario", "method"]).size().values
t = t.sort_values(["scenario", "PR_AUC"], key=lambda s: s.map(order) if s.name == "scenario" else -s)
pd.set_option("display.width", 120)
for sc, g in t.groupby("scenario", sort=False):
    print(f"\n=== {sc} ===")
    print(g.drop(columns="scenario").to_string(index=False))
