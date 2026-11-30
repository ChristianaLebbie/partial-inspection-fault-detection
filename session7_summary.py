"""Session 7: summaries for the supervisor's October 2026 feedback (tasks T1, T2, T3).

Run from the project folder after the experiments:
    python session7_summary.py
Each part is skipped if its result file is missing, so you can run it after any one experiment.
"""
from pathlib import Path
import pandas as pd

pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
R = Path("results")
ORDER = ["Logistic regression", "Random forest", "Histogram gradient boosting", "Neural network (MLP)", "XGBoost"]

# ------------------------------------------------------------------ T1: age ablation
if (R / "exp13_model_comparison.csv").exists() and (R / "exp14_age_ablation.csv").exists():
    d = pd.concat([pd.read_csv(R / "exp13_model_comparison.csv"), pd.read_csv(R / "exp14_age_ablation.csv")])
    print("\n" + "=" * 100 + "\nT1  Does the AGE feature help?  (AMA without age vs AMA, mean over seeds)\n" + "=" * 100)
    wins = []
    for ds, g in d.groupby("dataset", sort=False):
        for c in ["PR_AUC", "PR_AUC_hidden"]:
            if c not in g or g[c].isna().all():
                continue
            t = g.pivot_table(index="model_label", columns="features", values=c).reindex(ORDER)
            if not {"current", "AMA_no_age", "AMA"} <= set(t.columns):
                print(f"\n--- {ds}: not finished yet (run exp14 to the end) ---"); continue
            t = t[["current", "AMA_no_age", "AMA"]]
            t["history gain"] = t["AMA_no_age"] - t["current"]; t["age gain"] = t["AMA"] - t["AMA_no_age"]
            what = "all faults" if c == "PR_AUC" else "hidden faults only"
            print(f"\n--- {ds}: PR-AUC, {what} ---\n" + t.round(3).to_string())
            for mdl, v in t["age gain"].items():
                wins.append(dict(dataset=ds, metric=what, model=mdl, age_gain=v))
    w = pd.DataFrame(wins)
    if len(w):
      print("\nAge gain summary (positive = age helps):")
      print(f"  improved {int((w.age_gain > 0.005).sum())}, no real change (within +/-0.005) {int((w.age_gain.abs() <= 0.005).sum())}, "
            f"worse {int((w.age_gain < -0.005).sum())}, out of {len(w)} model-dataset-metric cases")
      print(w.groupby(["dataset", "metric"]).age_gain.agg(["mean", "min", "max"]).round(3).to_string())
if (R / "exp10_metropt.csv").exists():
    m = pd.read_csv(R / "exp10_metropt.csv")
    m = m[m.method.isin(["cur_last", "cur_last_age"])].pivot_table(index="event", columns="method", values="PR_AUC")
    m["age gain"] = m["cur_last_age"] - m["cur_last"]
    print("\n--- MetroPT-3 (from exp10, XGBoost): PR-AUC without age (cur_last) vs with age (cur_last_age) ---\n" + m.round(3).to_string())

# ------------------------------------------------------- T2: common false-alarm target
if (R / "exp15_fixed_false_alarm.csv").exists():
    print("\n" + "=" * 100 + "\nT2  Hidden vs visible faults at the SAME false-alarm level (AI4I-PMDI, realistic schedule, XGBoost)\n" + "=" * 100)
    if (R / "exp15_hidden_fault_counts.csv").exists():
        c = pd.read_csv(R / "exp15_hidden_fault_counts.csv")
        print("\nHow many records of each kind (mean over seeds):\n" + c.drop(columns="seed").mean().round(1).to_string())
    f = pd.read_csv(R / "exp15_fixed_false_alarm.csv")
    lab = ["Current readings only", "LOCF + flags + age", "AMA without age", "AMA"]
    for tgt, g in f.groupby("FA_target_per100"):
        t = g.groupby("label")[["FA_realised_per100", "recall_all", "recall_hidden", "recall_visible", "precision"]].mean().reindex(lab)
        print(f"\n--- target: {tgt:g} false alarms per 100 normal records ---\n" + t.round(3).to_string())

# ------------------------------------------------------------------ T3: MetroPT events
if (R / "exp16_metropt_events.csv").exists():
    print("\n" + "=" * 100 + "\nT3  MetroPT-3: each air leak separately (mean over seeds; delay = minutes after leak start)\n" + "=" * 100)
    e = pd.read_csv(R / "exp16_metropt_events.csv")
    lab = ["Current readings only", "AMA without age", "AMA"]
    cols = ["PR_AUC", "detected", "delay_min", "leak_windows_flagged", "FA_per_day", "FA_per_day_to_catch"]
    for tgt, g in e.groupby("FA_target_per_day"):
        print(f"\n--- threshold set for {tgt:g} false alarm(s) per day on held-out training data ---")
        t = g.groupby(["event", "label"])[cols].mean().round(3)
        t = t.reindex(pd.MultiIndex.from_product([sorted(g.event.unique()), lab], names=["event", "label"]))
        print(t.to_string())
        avg = g.groupby("label")[cols].mean().reindex(lab).round(3); avg.index = [f"AVERAGE  {i}" for i in avg.index]
        print(avg.to_string())
        print("(detected = share of seeds in which the leak raised an alarm; delay averaged over detected seeds only)")
