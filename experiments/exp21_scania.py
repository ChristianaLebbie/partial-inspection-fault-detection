"""Large real-fleet validation (SCANIA Component X, about 100,000 readouts of thousands of trucks).

Same question and protocol as the other datasets: when an inspection reports only some of the sensor groups,
does the truck's own history recover what the current inspection misses?
  * schedule: every readout reports one of three variable groups, drawn at random (random_mix, seed 100+seed), as
    for C-MAPSS; native missing values are kept;
  * inputs compared (XGBoost, same settings as exp13): current readings only; LOCF + missingness indicators;
    current + last earlier reading (no age); AMA (current + last reading + age); complete data as an upper reference;
  * evaluation: 5-fold CV grouped by truck, PR-AUC, ROC-AUC, recall at 1 false alarm per 100 normal readouts with
    the threshold chosen on inner out-of-fold training predictions only (as in exp15); paired bootstrap over trucks.
Label: readout within WINDOW time steps before a repair (see data_scania.py).

Run:  python experiments/exp21_scania.py
Env:  NSEEDS (default 3), TARGET_ROWS (default 100000), WINDOW (default 24), INNER (default 1)
Out:  results/exp21_scania.csv, results/exp21_scania_bootstrap.csv, results/predictions/exp21_*.npz
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data_scania import load_scania
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.evaluate import cv_predict, bootstrap_diff
from pfi.runner import append, log, PRED

SEEDS = [0, 1, 2][:int(os.environ.get("NSEEDS", 3))]
TARGET = int(os.environ.get("TARGET_ROWS", 100_000)); WINDOW = int(os.environ.get("WINDOW", 24))
INNER = bool(int(os.environ.get("INNER", 1))); FA = 1.0   # false alarms per 100 normal readouts

ds = load_scania(TARGET, WINDOW)
log(f"SCANIA: {len(ds.y)} readouts, {ds.meta['n_vehicles']} trucks ({ds.meta['repaired']} repaired), "
    f"{int(ds.y.sum())} fault readouts ({100 * ds.y.mean():.2f}%), {ds.X.shape[1]} sensor columns")
rows, preds = [], {}


def recall_at_fa(res, y, p):
    """Recall at FA false alarms per 100 normal readouts; threshold = quantile of inner out-of-fold normal scores."""
    a = np.zeros(len(y), bool)
    for inn in res["inner"]:
        idx, ip = inn["idx"], inn["p"]; t = np.quantile(ip[y[idx] == 0], 1 - FA / 100)
        a[inn["test"]] = p[inn["test"]] >= t
    return a[y == 1].mean(), 100 * (a & (y == 0)).sum() / (y == 0).sum()


Hc = past_features(ds.X, ds.unit, ds.order, stats=("last", "stale")).astype("float32")  # same for every seed
for seed in SEEDS:
    sch = random_mix(ds, 100 + seed)
    X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale")).astype("float32")
    builds = {
        "current": lambda tr: build_features("current", X, H, ds.static, tr),
        "locf_ind": lambda tr: build_features("locf_ind", X, H, ds.static, tr),
        "cur_last": lambda tr: build_features("cur_last", X, H, ds.static, tr),
        "AMA": lambda tr: build_features("ama", X, H, ds.static, tr),
        "complete": lambda tr: build_features("current", ds.X, Hc, ds.static, tr),
        "complete+history": lambda tr: build_features("ama", ds.X, Hc, ds.static, tr),
    }
    for feats, build in builds.items():
        t0 = time.time(); res = cv_predict(ds, build, seed, inner=INNER)
        p = res["p"]; preds[(feats, seed)] = p
        np.savez_compressed(PRED / f"exp21_scania_{feats.replace('+', '_')}_s{seed}.npz", p=p, fold=res["fold"])
        r = dict(dataset="SCANIA Component X", features=feats, seed=seed, seconds=time.time() - t0,
                 PR_AUC=average_precision_score(ds.y, p), ROC_AUC=roc_auc_score(ds.y, p))
        if INNER:
            r["recall_at_1FA"], r["FA_per100"] = recall_at_fa(res, ds.y, p)
        rows.append(r); log("seed", seed, feats, "PR-AUC", round(r["PR_AUC"], 3), "| recall@1FA", round(r.get("recall_at_1FA", np.nan), 3),
                            "| min", round(r["seconds"] / 60, 1))
        append(rows, "exp21_scania.csv")

# paired bootstrap over trucks, pooled over seeds
boot = []
for a, b, label in [("current", "AMA", "AMA - current"), ("locf_ind", "AMA", "AMA - LOCF+indicators"),
                    ("cur_last", "AMA", "AMA - current+last (age effect)"), ("AMA", "complete", "complete - AMA")]:
    d = bootstrap_diff(ds.y, ds.unit, [preds[(a, s)] for s in SEEDS], [preds[(b, s)] for s in SEEDS], B=1000, seed=1)
    boot.append(dict(comparison=label, **d)); log(label, {k: round(v, 4) for k, v in d.items()})
append(boot, "exp21_scania_bootstrap.csv")
log("done")
