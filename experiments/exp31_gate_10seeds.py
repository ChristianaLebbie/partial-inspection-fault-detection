"""Strengthening (for the papers): evidence gate vs AMA vs LOCF + indicators on AI4I-PMDI with 10 schedules
(seeds 0-9) instead of 5, to settle whether the gate's small lead over AMA is real. Same protocol as exp23;
XGBoost threads fixed (NJOBS=10) for every input so that thread count cannot differ between inputs.

Out: results/exp31_gate_10seeds.csv, results/exp31_gate_10seeds_bootstrap.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=10); SEEDS = list(range(10))
ds = load_ai4i(); rows, preds, hid = [], {}, {}
for seed in SEEDS:
    sch = ai4i_realistic(ds, 100 + seed); X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale")); hidden = hidden_mask(ds, sch); hid[seed] = hidden
    builds = {"current": lambda tr: build_features("current", X, H, ds.static, tr),
              "locf_ind": lambda tr: build_features("locf_ind", X, H, ds.static, tr),
              "AMA": lambda tr: build_features("cur_last", X, H, ds.static, tr),
              "ev_gate": lambda tr: build_strong("ev_gate", X, H, ds.static, ds.y, tr)}
    for rep, b in builds.items():
        p = cv_predict(ds, b, seed, inner=False, params=PARAMS)["p"]; preds[(rep, seed)] = p
        keep = hidden | (ds.y == 0)
        rows.append(dict(seed=seed, method=rep, PR_AUC=average_precision_score(ds.y, p),
                         PR_AUC_hidden=average_precision_score(ds.y[keep], p[keep])))
        log(seed, rep, round(rows[-1]["PR_AUC"], 4))
    append(rows, "exp31_gate_10seeds.csv")
boot = []
for a, b in [("AMA", "ev_gate"), ("locf_ind", "ev_gate"), ("locf_ind", "AMA"), ("current", "ev_gate")]:
    d = bootstrap_diff(ds.y, ds.unit, [preds[(a, s)] for s in SEEDS], [preds[(b, s)] for s in SEEDS], B=2000, seed=1)
    boot.append(dict(comparison=f"{b} - {a}", **d)); log(b, "-", a, {k: round(v, 4) for k, v in d.items()})
    append(boot, "exp31_gate_10seeds_bootstrap.csv")
log("done")
