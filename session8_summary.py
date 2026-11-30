"""Session 8: reconstruction vs identification (Chapter 2). Run after experiments/exp17_reconstruction_vs_identification.py:
    python session8_summary.py

Reading the tables
  R2      how well the old reading estimates today's value (1 perfect, 0 useless, below 0 worse than useless)
  sep     how well a value separates faulty from normal records (0 = no information, 1 = perfect)
          "carried" = the old reading, "true" = today's real value (only known because the schedule is simulated)
  PR-AUC  fault identification by XGBoost, current readings only vs with history
"""
import pandas as pd
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
AGE_ORDER = ["1", "2", "3", "4-5", "6-10", "11+"]

s = pd.read_csv("results/exp17_reconstruction_by_sensor.csv")
r = pd.read_csv("results/exp17_identification_by_bin.csv")
print("=" * 100 + "\nPART A  Old reading as an ESTIMATE of today's value vs as EVIDENCE of a fault (mean over sensors and seeds)\n" + "=" * 100)
for (ds, hv), g in s.groupby(["dataset", "history"], sort=False):
    for cname, gg in g.groupby("condition", sort=False):
        t = gg.groupby("age")[["R2_reconstruction", "sep_carried", "sep_true", "n"]].mean().reindex([a for a in AGE_ORDER if a in gg.age.unique()])
        t.columns = ["R2 (estimate)", "sep carried (evidence)", "sep true (complete data)", "pairs"]
        t.index.name = "age (inspections)"
        print(f"\n--- {ds} | history {hv} | {cname} ---\n" + t.round(3).to_string())

print("\n" + "=" * 100 + "\nPART B  Fault identification (PR-AUC) by bin of records (mean over seeds)\n" + "=" * 100)
cols = [c for c in r.columns if c.startswith("PR_AUC")]
for (ds, bt), g in r.groupby(["dataset", "bin_type"], sort=False):
    t = g.groupby("bin", sort=False)[["n", "faults"] + cols].mean()
    t["history gain (raw)"] = t["PR_AUC history raw"] - t["PR_AUC current"]
    if "PR_AUC history normalised" in t:
        t["history gain (normalised)"] = t["PR_AUC history normalised"] - t["PR_AUC current"]
    print(f"\n--- {ds} | {bt} ---\n" + t.round(3).to_string())

print("\n" + "=" * 100 + "\nPART C  The same by SENSOR (all ages together, all conditions; mean over seeds)\n" + "=" * 100)
for (ds, hv), g in s[s.condition == "all"].groupby(["dataset", "history"], sort=False):
    w = g.assign(wR2=g.R2_reconstruction * g.n, wc=g.sep_carried * g.n, wt=g.sep_true * g.n).groupby("sensor")[["wR2", "wc", "wt", "n"]].sum()
    t = pd.DataFrame({"R2 (estimate)": w.wR2 / w.n, "sep carried (evidence)": w.wc / w.n, "sep true (complete data)": w.wt / w.n})
    t["evidence kept"] = t["sep carried (evidence)"] / t["sep true (complete data)"]
    print(f"\n--- {ds} | history {hv} ---\n" + t.sort_values("sep true (complete data)", ascending=False).round(3).to_string())
