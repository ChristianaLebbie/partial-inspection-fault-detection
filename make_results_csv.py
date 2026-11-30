"""Collect your experiment results into CSV files you can send.

Run from the project folder (pfi_experiments_code), with the .venv active:
    python make_results_csv.py

It creates:
    results_for_supervisor/summary/   one CSV per experiment, averaged over seeds (mean and SD)
    results_for_supervisor/raw/       your original per-seed CSV files
    results_for_supervisor.zip        the same folder in one zip, ready to attach
Only the experiments in the report are included.
"""
import shutil
from pathlib import Path
import pandas as pd

RES = Path("results")
OUT = Path("results_for_supervisor")

# file name -> (report section, short name, columns that define one result row)
FILES = {
    "exp1_ai4i_methods.csv": ("1.1-1.3", "ch1_history_methods_ai4i", ["scenario", "method"]),
    "exp13_model_comparison.csv": ("1.4", "ch1_AMA_five_classifiers", ["dataset", "model_label", "features"]),
    "exp10_metropt.csv": ("1.5", "ch1_metropt_real_data", ["event", "method"]),
    "exp8_reliability.csv": ("2.1", "ch2_reliability_by_age", None),
    "exp2_shuffled_history.csv": ("2.2", "ch2_shuffle_test", ["dataset", "history"]),
    "exp3_consecutive_missing.csv": ("2.3", "ch2_sensor_outages", ["dataset", "mean_run", "outage_rate", "method"]),
    "exp4_schedule_change.csv": ("2.4", "ch2_schedule_change", ["dataset", "train_policy", "test_policy", "method"]),
    "exp5_operating_conditions.csv": ("2.5", "ch2_operating_conditions", ["fd", "history", "method"]),
    "exp12_metropt_stress.csv": ("Ch2", "ch2_metropt_checks", ["test", "variant", "method", "event"]),
}
SKIP = {"seed", "seconds", "n_train", "train_faults", "n_test", "test_faults"}

if OUT.exists():
    shutil.rmtree(OUT)
(OUT / "summary").mkdir(parents=True)
(OUT / "raw").mkdir()

index = []
for fname, (section, short, keys) in FILES.items():
    src = RES / fname
    if not src.exists():
        print(f"  not found, skipped: {fname}")
        continue
    d = pd.read_csv(src)
    shutil.copy(src, OUT / "raw" / fname)
    if keys is None:  # already one row per result (no seeds)
        s = d.copy()
    else:
        keys = [k for k in keys if k in d.columns]
        metrics = [c for c in d.select_dtypes("number").columns if c not in SKIP and c not in keys]
        g = d.groupby(keys, sort=False, dropna=False)
        s = g[metrics].mean().round(4)
        if "PR_AUC" in d.columns and "seed" in d.columns:
            s["PR_AUC_SD"] = g["PR_AUC"].std().round(4)
            s["n_seeds"] = g["seed"].nunique()
        s = s.reset_index()
    s.to_csv(OUT / "summary" / f"{short}.csv", index=False)
    index.append(dict(report_section=section, summary_file=f"summary/{short}.csv", raw_file=f"raw/{fname}", rows=len(s)))
    print(f"  {short}.csv  ({len(s)} rows)")

pd.DataFrame(index).to_csv(OUT / "README_files.csv", index=False)
shutil.make_archive(str(OUT), "zip", OUT)
print(f"\nDone. Folder: {OUT.resolve()}\nZip:    {OUT.resolve()}.zip")
