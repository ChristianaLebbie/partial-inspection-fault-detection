"""Two robustness checks of the evidence gate (for the papers).

1. Raw C-MAPSS FD002 (six operating conditions, NO normalisation): the thesis R^2 gate removed all history here
   (0.831, same as current readings). Does the evidence gate keep the useful history?
   Inputs: current, AMA (current + last), R^2 gate (thesis 'gated', tau 0.5), evidence gate (tau 0.5).
2. AI4I-PMDI: sensitivity of the evidence gate to its cut-off tau (0.3, 0.5, 0.7), 5 seeds.

Out: results/exp25_gate_checks.csv, results/exp25_gate_checks_bootstrap.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong, kept_sensors
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 10)))
rows, boot = [], []

# 1. raw FD002
ds = load_cmapss("FD002"); static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
preds = {}
for seed in [0, 1, 2]:
    X = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    log("raw FD002 seed", seed, "evidence gate keeps", kept_sensors(X, H, ds.y, np.arange(len(ds.y))))
    builds = {"current": lambda tr: build_features("current", X, H, static, tr),
              "AMA": lambda tr: build_features("cur_last", X, H, static, tr),
              "R2_gate": lambda tr: build_features("gated", X, H, static, tr),
              "ev_gate": lambda tr: build_strong("ev_gate", X, H, static, ds.y, tr)}
    for rep, b in builds.items():
        p = cv_predict(ds, b, seed, inner=False, params=PARAMS)["p"]; preds[(rep, seed)] = p
        rows.append(dict(check="raw FD002", features=rep, seed=seed, PR_AUC=average_precision_score(ds.y, p)))
        log("raw FD002", seed, rep, round(rows[-1]["PR_AUC"], 4)); append(rows, "exp25_gate_checks.csv")
for a, b in [("AMA", "ev_gate"), ("R2_gate", "ev_gate"), ("current", "ev_gate")]:
    d = bootstrap_diff(ds.y, ds.unit, [preds[(a, s)] for s in range(3)], [preds[(b, s)] for s in range(3)], B=1000, seed=1)
    boot.append(dict(check="raw FD002", comparison=f"{b} - {a}", **d)); append(boot, "exp25_gate_checks_bootstrap.csv")

# 2. AI4I tau sensitivity
ds = load_ai4i(); preds = {}
for seed in range(5):
    sch = ai4i_realistic(ds, 100 + seed); X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale")); hidden = hidden_mask(ds, sch)
    for tau in (0.3, 0.5, 0.7):
        log("AI4I seed", seed, "tau", tau, "keeps", kept_sensors(X, H, ds.y, np.arange(len(ds.y)), tau))
        p = cv_predict(ds, lambda tr: build_strong("ev_gate", X, H, ds.static, ds.y, tr, tau=tau), seed, inner=False, params=PARAMS)["p"]
        preds[(tau, seed)] = p; keep = hidden | (ds.y == 0)
        rows.append(dict(check="AI4I tau", features=f"ev_gate tau={tau}", seed=seed, PR_AUC=average_precision_score(ds.y, p),
                         PR_AUC_hidden=average_precision_score(ds.y[keep], p[keep])))
        log("AI4I", seed, tau, round(rows[-1]["PR_AUC"], 4)); append(rows, "exp25_gate_checks.csv")
log("done")
