"""Strengthening (for the papers): normal-behaviour models (NBM) with and without history on CARE wind farm A.

The CARE benchmark is designed for normal-behaviour modelling: learn how each sensor behaves in normal operation from
the other sensors, and flag records whose measured values deviate from the prediction. Under a partial-inspection
schedule the NBM only sees the sensors measured now; the question is whether the turbine's own last readings give
the NBM a better picture of "normal", so that deviations caused by a developing fault stand out more.

For every sensor j and every outer fold (leave-one-turbine-out), an XGBoost regressor predicts j from
  * current : the other sensors measured at the same inspection (unmeasured left missing);
  * history : the same plus the last earlier reading of every sensor (including j itself);
  * complete: all other sensors at the same time (complete data, reference).
Regressors are trained on NORMAL records of the training turbines where j is measured (current/history) or on all
normal records (complete). Anomaly score of a record = mean over its measured sensors of |residual| / s_j, with s_j
the residual standard deviation on the training normals. Measures: PR-AUC and ROC-AUC of the score against the fault
labels; paired bootstrap over recordings, pooled over seeds.

Out: results/exp33_care_nbm.csv, results/exp33_care_nbm_bootstrap.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data_care import load_care
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.evaluate import bootstrap_diff
from pfi.runner import append, log

NJ = int(os.environ.get("NJOBS", 10)); SEEDS = [0, 1][:int(os.environ.get("NSEEDS", 2))]
REG = dict(n_estimators=150, max_depth=4, learning_rate=0.1, subsample=0.8, tree_method="hist", n_jobs=NJ, verbosity=0)
ds = load_care("A"); y = ds.y; n = len(y); asset = ds.meta["asset"]; sensors = list(ds.X.columns)
rows, preds = [], {}
for seed in SEEDS:
    Xo = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups)
    H = past_features(Xo, ds.unit, ds.order, stats=("last",)).astype("float32")
    measured = Xo.notna().to_numpy()
    scores = {v: np.zeros(n) for v in ("current", "history", "complete")}
    counts = {v: np.zeros(n) for v in ("current", "history", "complete")}
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), y, asset)):
        trn = tr[y[tr] == 0]
        for j, s in enumerate(sensors):
            others = [c for c in sensors if c != s]
            inputs = {"current": Xo[others], "history": pd.concat([Xo[others], H], axis=1), "complete": ds.X[others]}
            for v, Fin in inputs.items():
                ok = ds.X[s].notna().to_numpy()
                fit_rows = trn[ok[trn]] if v == "complete" else trn[measured[trn, j]]
                m = xgb.XGBRegressor(**REG, random_state=seed); m.fit(Fin.iloc[fit_rows], ds.X[s].iloc[fit_rows])
                sd = np.std(ds.X[s].iloc[fit_rows].to_numpy() - m.predict(Fin.iloc[fit_rows])) + 1e-6
                rows_te = te[ok[te]] if v == "complete" else te[measured[te, j]]
                r = np.abs(ds.X[s].iloc[rows_te].to_numpy() - m.predict(Fin.iloc[rows_te])) / sd
                scores[v][rows_te] += r; counts[v][rows_te] += 1
        log("seed", seed, "fold", f, "done")
    for v in scores:
        p = scores[v] / np.maximum(counts[v], 1); preds[(v, seed)] = p
        rows.append(dict(seed=seed, inputs=v, PR_AUC=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p)))
        log("seed", seed, v, round(rows[-1]["PR_AUC"], 4), round(rows[-1]["ROC_AUC"], 4))
    append(rows, "exp33_care_nbm.csv")
boot = []
for a, b in [("current", "history"), ("history", "complete"), ("current", "complete")]:
    d = bootstrap_diff(y, ds.unit, [preds[(a, s)] for s in SEEDS], [preds[(b, s)] for s in SEEDS], B=1000, seed=1)
    boot.append(dict(comparison=f"{b} - {a}", **d)); log(b, "-", a, {k: round(v, 4) for k, v in d.items()})
    append(boot, "exp33_care_nbm_bootstrap.csv")
log("done")
