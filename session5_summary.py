"""Session 5: the remaining stress tests asked for by Prof. Xu.

Run from the project folder after the three experiments have finished:
    python session5_summary.py
Each part is skipped (with a note) if its results file is not there yet.

  Part 1  consecutive missing observations   experiments/exp3_consecutive_missing.py
  Part 2  acquisition-schedule changes        experiments/exp4_schedule_change.py
  Part 3  different operating conditions      experiments/exp5_operating_conditions.py
  Part 4  MetroPT-3 versions of 1 and 2       experiments/exp12_metropt_stress.py (already run)
All numbers are PR-AUC averaged over seeds unless stated (higher is better).
"""
from pathlib import Path
import pandas as pd

pd.set_option("display.width", 140)
R = Path("results")


def load(name):
    p = R / name
    if not p.exists():
        print(f"\n[{name} not found yet - run its experiment first]")
        return None
    return pd.read_csv(p)


# Part 1: consecutive missing observations
d = load("exp3_consecutive_missing.csv")
if d is not None:
    print("\n=== Part 1. Consecutive missing observations (outages on top of the schedule) ===")
    print("mean_run = average length of an outage in inspections (0 = no outages)")
    for ds, g in d.groupby("dataset"):
        print(f"\n{ds}: PR-AUC")
        print(g.pivot_table(index="mean_run", columns="method", values="PR_AUC").round(3).to_string())
        if g["recall_hidden"].notna().any():
            print(f"{ds}: share of HIDDEN faults caught")
            print(g.pivot_table(index="mean_run", columns="method", values="recall_hidden").round(3)[["current", "cur_last"]].to_string())

# Part 2: schedule change between training and deployment
d = load("exp4_schedule_change.csv")
if d is not None:
    print("\n=== Part 2. Acquisition-schedule change (AI4I-PMDI) ===")
    d["changed"] = d.train_policy != d.test_policy
    print("Mean PR-AUC when the schedule stays the same vs when it changes:")
    print(d.pivot_table(index="changed", columns="method", values="PR_AUC").round(3).rename(index={False: "same schedule", True: "changed schedule"}).to_string())
    m = d[d.changed].groupby(["train_policy", "test_policy", "method"]).PR_AUC.mean().unstack()
    wins = int((m["cur_last"] > m["current"]).sum())
    print(f"\nChanged combinations where history (cur_last) beats current only: {wins} of {len(m)}")

# Part 3: operating conditions
d = load("exp5_operating_conditions.csv")
if d is not None:
    d = d[d.fd.isin(["FD001", "FD002"])]
    print("\n=== Part 3. Operating conditions (C-MAPSS) ===")
    print("raw = last reading whatever the condition; same-cond = last reading under the same condition;")
    print("normalised = readings compared within each condition; complete = no missing values (reference)")
    for fd, g in d.groupby("fd"):
        print(f"\n{fd}: PR-AUC")
        print(g.pivot_table(index="history", columns="method", values="PR_AUC").round(3).to_string())

# Part 4: MetroPT-3 (real compressor)
d = load("exp12_metropt_stress.csv")
if d is not None:
    print("\n=== Part 4. MetroPT-3 real compressor: outages and schedule change ===")
    for test, g in d[d.test != "shuffle"].groupby("test"):
        print(f"\n{test}: PR-AUC (mean over seeds and 3 air leaks)")
        print(g.pivot_table(index="variant", columns="method", values="PR_AUC").round(3).to_string())
