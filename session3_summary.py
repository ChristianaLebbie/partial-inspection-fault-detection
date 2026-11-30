"""Session 3: which historical information remains reliable? (reads results/exp8_reliability.csv)

Run from the project folder after experiments/exp8_reliability.py:
    python session3_summary.py

R2 = how well the LAST earlier reading of a sensor predicts its CURRENT reading.
  1.0   the old reading is as good as a new one (fully reliable)
  0.0   no better than guessing the average
  < 0   worse than guessing the average (misleading)
Columns = how many inspections old the last reading is.
"""
import pandas as pd

d = pd.read_csv("results/exp8_reliability.csv")
d["age"] = [f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 1e6 else f"{lo}+") for lo, hi in zip(d.lo, d.hi)]
ages = list(dict.fromkeys(d.sort_values("lo")["age"]))
pd.set_option("display.width", 140)


def show(title, sub, index):
    t = sub.pivot_table(index=index, columns="age", values="R2").reindex(columns=[a for a in ages if a in set(sub.age)])
    print(f"\n=== {title} ===  (columns: age of last reading, in inspections)")
    print(t.round(2).to_string())


show("AI4I-PMDI", d[d.dataset == "AI4I-PMDI"], "sensor")
show("C-MAPSS FD001 (one operating condition)", d[d.dataset == "C-MAPSS FD001"], "sensor")
fd2 = d[(d.dataset == "C-MAPSS FD002") & (d.lo <= 3)]
show("C-MAPSS FD002 (six operating conditions): raw vs normalised within condition", fd2, ["sensor", "readings"])
