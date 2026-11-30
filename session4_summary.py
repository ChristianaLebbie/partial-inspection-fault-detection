"""Session 4: shuffled-history test. Does the gain come from the machine's OWN RECENT history?

Run from the project folder after experiments/exp2_shuffled_history.py and
experiments/exp12_metropt_stress.py:
    python session4_summary.py

History variants (all strictly past, no labels):
  none         no history (current sensors only)
  true         the machine's most recent earlier reading (our method)
  random_past  a random earlier reading of the same machine (keeps the machine, breaks recency)
  old_past     a reading at least 10 inspections old (AI4I, C-MAPSS)
  older_1h/1day  a reading at least 1 hour / 1 day old (MetroPT-3)
  unit_mean    the average of all the machine's earlier readings
  other_unit   another machine's history (breaks the link to this machine)
"""
import pandas as pd

pd.set_option("display.width", 120)
order = ["none", "true", "random_past", "old_past", "older_1h", "older_1day", "unit_mean", "other_unit"]


def show(title, t):
    t = t.reindex([o for o in order if o in t.index])
    t["gain_vs_none"] = (t["PR_AUC"] - t.loc["none", "PR_AUC"]).round(3)
    print(f"\n=== {title} ===")
    print(t.round(3).to_string())


e = pd.read_csv("results/exp2_shuffled_history.csv")
for ds, g in e.groupby("dataset"):
    cols = ["PR_AUC", "recall_hidden"] if g["recall_hidden"].notna().any() else ["PR_AUC"]
    show(f"{ds}  (mean over {g.seed.nunique()} seeds)", g.groupby("history")[cols].mean())

m = pd.read_csv("results/exp12_metropt_stress.csv")
m = m[m.test == "shuffle"]
show(f"MetroPT-3, real compressor  (mean over {m.seed.nunique()} seeds and 3 air leaks)",
     m.groupby("variant")[["PR_AUC"]].mean().rename_axis("history"))
