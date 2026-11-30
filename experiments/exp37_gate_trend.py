"""New approach for the paper (Prof. Xu, 30 Nov: "explore some new approaches"): evidence-gated history plus a short
history of the sensors whose history is kept, aimed at FULLY hidden faults (no causal sensor measured now).

Inputs on AI4I-PMDI (10 realistic schedules, exp31 protocol):
  AMA            current readings + last earlier reading of every sensor
  ev_gate        AMA, but history only for sensors whose last reading keeps >= half of its fault evidence (training data)
  ev_gate_trend  ev_gate + mean and slope of the last earlier readings of the kept sensors
  ev_gate_lags   ev_gate + second and third last readings of the kept sensors
Reported: PR-AUC (all, hidden) and recall at 1 false alarm per 100 normal records (threshold from inner out-of-fold
scores of the training units, no test data), split into visible, partly hidden and fully hidden faults.
Paired bootstrap over machines against ev_gate and AMA.
Out: results/exp37_gate_trend.csv, results/exp37_gate_trend_bootstrap.csv
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "analysis"))
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import build_features, _cols
from pfi.strong import kept_sensors
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log
from sv_common import CAUSAL

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 4)))
SEEDS = list(range(int(os.environ.get("NSEEDS", 10))))
ds = load_ai4i(); rows, preds = [], {}


def alarms(res, y, target=1.0):
    a = np.zeros(len(y), bool)
    for k, inn in enumerate(res["inner"]):
        t = np.quantile(inn["p"][y[inn["idx"]] == 0], 1 - target / 100, method="higher")
        te = inn["test"]; a[te] = res["p"][te] > t
    return a


for seed in SEEDS:
    sch = ai4i_realistic(ds, 100 + seed); X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale", "lag2", "lag3", "mean", "slope"))
    hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch); mode = ds.meta["mode"]
    part = np.array([h and any(s in ds.groups[c] for s in CAUSAL[m]) for h, m, c in zip(hid, mode, sch)])
    full = hid & ~part

    def gate(extra):
        def b(tr):
            keep = kept_sensors(X, H, ds.y, tr)
            F = [X, _cols(H, "last", keep)] + [_cols(H, e, keep) for e in extra] + [ds.static]
            return pd.concat(F, axis=1)
        return b

    builds = {"AMA": lambda tr: build_features("cur_last", X, H, ds.static, tr),
              "ev_gate": gate([]), "ev_gate_trend": gate(["mean", "slope"]), "ev_gate_lags": gate(["lag2", "lag3"])}
    for rep, b in builds.items():
        res = cv_predict(ds, b, seed, inner=True, params=PARAMS); p = res["p"]; preds[(rep, seed)] = p
        al = alarms(res, ds.y); keep = hid | (ds.y == 0); pos = ds.y == 1
        rows.append(dict(seed=seed, method=rep, PR_AUC=average_precision_score(ds.y, p),
                         PR_AUC_hidden=average_precision_score(ds.y[keep], p[keep]),
                         recall_all=al[pos].mean(), recall_visible=al[pos & vis].mean(),
                         recall_partly=al[pos & part].mean(), recall_fully=al[pos & full].mean(),
                         FA_per100=100 * al[ds.y == 0].mean()))
        log(seed, rep, {k: round(v, 4) for k, v in rows[-1].items() if isinstance(v, float)})
    append(rows, "exp37_gate_trend.csv")

boot = []
for a, b in [("ev_gate", "ev_gate_trend"), ("ev_gate", "ev_gate_lags"), ("AMA", "ev_gate_trend"), ("AMA", "ev_gate")]:
    d = bootstrap_diff(ds.y, ds.unit, [preds[(a, s)] for s in SEEDS], [preds[(b, s)] for s in SEEDS], B=2000, seed=1)
    boot.append(dict(comparison=f"{b} - {a}", **d)); log(b, "-", a, {k: round(v, 4) for k, v in d.items()})
    append(boot, "exp37_gate_trend_bootstrap.csv")
log("done")
