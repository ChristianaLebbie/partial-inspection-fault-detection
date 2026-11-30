"""Strengthening studies C and D (for the papers): change features (delta) and evidence-gated history.

Same protocol as the thesis (exp1 / exp13 / exp15): realistic schedule on AI4I-PMDI (5 seeds), uniform random
schedule on C-MAPSS FD001 and FD002 (3 seeds), XGBoost with the fixed thesis settings, 5-fold CV grouped by unit,
inner grouped CV on training units only for thresholds. FD002 readings are normalised within operating condition
for EVERY representation (training units only), so all inputs see the same normalisation.

Representations: current; locf_ind; AMA (current + last); ama_delta; locf_ind_delta; ev_gate; ev_gate_delta.
Measures: PR-AUC; on AI4I-PMDI also hidden-fault PR-AUC and recall of hidden / visible / all faults at
1 false alarm per 100 normal records (threshold from inner out-of-fold normal scores).
Paired bootstrap over units (pooled over seeds) for each new representation against AMA and against locf_ind.

Run:  python experiments/exp23_strong_reps.py
Env:  ONLY (dataset name filter), NJOBS (default 6)
Out:  results/exp23_strong_reps.csv, results/exp23_strong_reps_bootstrap.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import build_features, condition_normalise
from pfi.strong import build_strong
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log

ONLY = os.environ.get("ONLY"); TAG = (ONLY or "all").replace(" ", "_"); PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 6)))
REPS = ["current", "locf_ind", "AMA", "ama_delta", "locf_ind_delta", "ev_gate", "ev_gate_delta"]
rows, boot = [], []


def recall_at_fa(res, y, p, masks, fa=1.0):
    a = np.zeros(len(y), bool)
    for inn in res["inner"]:
        idx, ip = inn["idx"], inn["p"]; t = np.quantile(ip[y[idx] == 0], 1 - fa / 100)
        a[inn["test"]] = p[inn["test"]] >= t
    out = {f"recall_{k}": a[m].mean() for k, m in masks.items()}
    out["FA_per100"] = 100 * (a & (y == 0)).sum() / (y == 0).sum()
    return out


for name, seeds in [("AI4I-PMDI", [0, 1, 2, 3, 4]), ("C-MAPSS FD001", [0, 1, 2]), ("C-MAPSS FD002", [0, 1, 2])]:
    if ONLY and ONLY not in name:
        continue
    ai4i = name == "AI4I-PMDI"; multi = name == "C-MAPSS FD002"
    if ai4i:
        ds = load_ai4i(); static = ds.static
    else:
        ds = load_cmapss(name.split()[-1])
        static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    preds = {}
    for seed in seeds:
        sch = ai4i_realistic(ds, 100 + seed) if ai4i else random_mix(ds, 100 + seed)
        X = apply_schedule(ds.X, sch, ds.groups)
        H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
        hidden = hidden_mask(ds, sch) if ai4i else None
        cache = {}

        def inputs(tr):
            """(X, H) as seen by every representation; within-condition normalisation on FD002 (training units)."""
            if not multi:
                return X, H
            key = (len(tr), int(tr[0]), int(tr[-1]))
            if key not in cache:
                Z = condition_normalise(X, ds.static["cond"].to_numpy(), tr)
                cache.clear(); cache[key] = (Z, past_features(Z, ds.unit, ds.order, stats=("last", "stale")))
            return cache[key]

        def make(rep):
            def build(tr):
                Xi, Hi = inputs(tr)
                if rep in ("current", "locf_ind"):
                    return build_features(rep, Xi, Hi, static, tr)
                if rep == "AMA":
                    return build_features("cur_last", Xi, Hi, static, tr)
                return build_strong(rep, Xi, Hi, static, ds.y, tr)
            return build

        for rep in REPS:
            t0 = time.time(); res = cv_predict(ds, make(rep), seed, inner=ai4i, params=PARAMS)
            p = res["p"]; preds[(rep, seed)] = p
            r = dict(dataset=name, features=rep, seed=seed, seconds=round(time.time() - t0, 1),
                     PR_AUC=average_precision_score(ds.y, p))
            if ai4i:
                keep = hidden | (ds.y == 0)
                r["PR_AUC_hidden"] = average_precision_score(ds.y[keep], p[keep])
                visible = visible_mask(ds, sch)
                r.update(recall_at_fa(res, ds.y, p, {"hidden": hidden, "visible": visible, "all": ds.y == 1}))
            rows.append(r); log(name, seed, rep, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)})
            append(rows, f"exp23_strong_reps_{TAG}.csv")
    for new in REPS[3:]:
        for base in ("AMA", "locf_ind"):
            d = bootstrap_diff(ds.y, ds.unit, [preds[(base, s)] for s in seeds], [preds[(new, s)] for s in seeds], B=1000, seed=1)
            boot.append(dict(dataset=name, comparison=f"{new} - {base}", **d)); log(name, new, "-", base, {k: round(v, 4) for k, v in d.items()})
            append(boot, f"exp23_strong_reps_bootstrap_{TAG}.csv")
log("done")
