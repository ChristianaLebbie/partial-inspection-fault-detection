"""Strengthening study A (for the papers, not the thesis): SCANIA Component X on the FULL fleet.

exp21 used a fixed sample of 2,121 trucks (about 100,000 readouts); the gain of AMA over current readings (+0.003)
was not significant there. This script repeats the main comparison on all trucks (about 1.12 million readouts,
23,550 trucks) with the same protocol, so that the bootstrap has about 11 times more trucks.

  * schedule, label, XGBoost settings, 5-fold CV grouped by truck: identical to exp21;
  * inputs: current readings only; LOCF + missingness indicators; AMA (current + last reading, no age, as in the
    thesis); complete data (upper reference);
  * no inner CV (PR-AUC and the paired bootstrap do not need thresholds), to keep the run feasible on a laptop;
  * paired bootstrap over trucks, pooled over seeds.

Run:  python experiments/exp22_scania_full.py
Env:  NSEEDS (default 3), NJOBS (XGBoost threads, default 8), TARGET_ROWS (default all)
Out:  results/exp22_scania_full.csv, results/exp22_scania_full_bootstrap.csv, results/predictions/exp22_*.npz
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import time
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data_scania import load_scania
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log, PRED

SEEDS = [0, 1, 2][:int(os.environ.get("NSEEDS", 3))]
NJOBS = int(os.environ.get("NJOBS", 8))
TARGET = int(os.environ.get("TARGET_ROWS", 10_000_000))
PARAMS = dict(XGB, n_jobs=NJOBS)

ds = load_scania(TARGET, 24)
log(f"SCANIA full: {len(ds.y)} readouts, {ds.meta['n_vehicles']} trucks ({ds.meta['repaired']} repaired), "
    f"{int(ds.y.sum())} fault readouts ({100 * ds.y.mean():.2f}%), {ds.X.shape[1]} sensor columns")
rows, preds = [], {}
for seed in SEEDS:
    sch = random_mix(ds, 100 + seed)
    X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale")).astype("float32")
    builds = {
        "current": lambda tr: build_features("current", X, H, ds.static, tr),
        "locf_ind": lambda tr: build_features("locf_ind", X, H, ds.static, tr),
        "AMA": lambda tr: build_features("cur_last", X, H, ds.static, tr),
        "ev_gate": lambda tr: build_strong("ev_gate", X, H, ds.static, ds.y, tr),
        "complete": lambda tr: build_features("current", ds.X, H, ds.static, tr),
    }
    for feats, build in builds.items():
        t0 = time.time(); res = cv_predict(ds, build, seed, inner=False, params=PARAMS)
        p = res["p"]; preds[(feats, seed)] = p
        np.savez_compressed(PRED / f"exp22_scania_full_{feats}_s{seed}.npz", p=p, fold=res["fold"])
        r = dict(dataset="SCANIA Component X (full fleet)", features=feats, seed=seed, seconds=time.time() - t0,
                 PR_AUC=average_precision_score(ds.y, p), ROC_AUC=roc_auc_score(ds.y, p))
        rows.append(r); log("seed", seed, feats, "PR-AUC", round(r["PR_AUC"], 4), "| min", round(r["seconds"] / 60, 1))
        append(rows, "exp22_scania_full.csv")
    del X, H

boot = []
for a, b, label in [("current", "AMA", "AMA - current"), ("locf_ind", "AMA", "AMA - LOCF+indicators"),
                    ("AMA", "complete", "complete - AMA"), ("current", "complete", "complete - current"),
                    ("locf_ind", "ev_gate", "ev_gate - LOCF+indicators"), ("AMA", "ev_gate", "ev_gate - AMA")]:
    d = bootstrap_diff(ds.y, ds.unit, [preds[(a, s)] for s in SEEDS], [preds[(b, s)] for s in SEEDS], B=1000, seed=1)
    boot.append(dict(comparison=label, **d)); log(label, {k: round(v, 4) for k, v in d.items()})
    append(boot, "exp22_scania_full_bootstrap.csv")
log("done")
