"""Correction of the FD002 baseline in the classifier comparison (exp13 / exp14).

In exp13 the FD002 baseline "current readings only" used raw readings (operating condition given as one-hot input),
while AMA used readings normalized within operating condition (statistics from training units only). This mixes the
effect of history with the effect of normalization. Here the current-readings baseline is normalized in exactly the
same way as AMA, with the same five classifiers, seeds, schedules and grouped folds, so that the difference between
the two columns is the effect of history alone.
Out: results/exp39_fd002_current_normalized.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import time
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data import load_cmapss
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features, condition_normalise
from pfi.evaluate import cv_predict
from pfi.models import MODEL_LABELS
from pfi.runner import append, log

MODELS = ["logreg", "rf", "hgb", "mlp", "xgb"]
SEEDS = [0, 1, 2]
rows = []
ds = load_cmapss("FD002")
static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
cond = ds.static["cond"].to_numpy()
for seed in SEEDS:
    X = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))

    def current_norm(tr):
        Z = condition_normalise(X, cond, tr)
        return build_features("current", Z, H, static, tr)

    for model in MODELS:
        t0 = time.time()
        res = cv_predict(ds, current_norm, seed, inner=False, params={"model": model})
        rows.append(dict(dataset="C-MAPSS FD002", model=model, model_label=MODEL_LABELS[model],
                         features="current (normalized within condition)", seed=seed, seconds=time.time() - t0,
                         PR_AUC=average_precision_score(ds.y, res["p"]), ROC_AUC=roc_auc_score(ds.y, res["p"])))
        log(seed, model, round(rows[-1]["PR_AUC"], 4))
        append(rows, "exp39_fd002_current_normalized.csv")
log("done")
