"""Sharper evidence gate (for the papers): decide by sensor AND age of the last reading (exp31 protocol, 10 seeds).

Inputs on AI4I-PMDI: AMA; evidence gate (per sensor); sensor-and-age evidence gate. Also C-MAPSS FD001 / FD002
(3 seeds, FD002 normalised within condition) to check that the sharper gate does not discard useful history.
Out: results/exp35_age_gate.csv, results/exp35_age_gate_bootstrap.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import build_features, condition_normalise
from pfi.strong import build_strong
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 4)))
rows, boot = [], []
for name, seeds in [("AI4I-PMDI", range(10)), ("C-MAPSS FD001", range(3)), ("C-MAPSS FD002", range(3))]:
    ai4i = name == "AI4I-PMDI"; multi = name.endswith("FD002")
    ds = load_ai4i() if ai4i else load_cmapss(name.split()[-1])
    static = ds.static if ai4i else pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    preds = {}
    for seed in seeds:
        sch = ai4i_realistic(ds, 100 + seed) if ai4i else random_mix(ds, 100 + seed)
        X = apply_schedule(ds.X, sch, ds.groups); H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
        hidden = hidden_mask(ds, sch) if ai4i else None; cache = {}

        def inputs(tr):
            if not multi:
                return X, H
            key = (len(tr), int(tr[0]), int(tr[-1]))
            if key not in cache:
                Z = condition_normalise(X, ds.static["cond"].to_numpy(), tr)
                cache.clear(); cache[key] = (Z, past_features(Z, ds.unit, ds.order, stats=("last", "stale")))
            return cache[key]

        def make(rep):
            def b(tr):
                Xi, Hi = inputs(tr)
                return build_features("cur_last", Xi, Hi, static, tr) if rep == "AMA" else build_strong(rep, Xi, Hi, static, ds.y, tr)
            return b

        for rep in ("AMA", "ev_gate", "ev_age_gate"):
            p = cv_predict(ds, make(rep), seed, inner=False, params=PARAMS)["p"]; preds[(rep, seed)] = p
            r = dict(dataset=name, seed=seed, method=rep, PR_AUC=average_precision_score(ds.y, p))
            if ai4i:
                keep = hidden | (ds.y == 0); r["PR_AUC_hidden"] = average_precision_score(ds.y[keep], p[keep])
            rows.append(r); log(name, seed, rep, round(r["PR_AUC"], 4))
        append(rows, "exp35_age_gate.csv")
    for a, b in [("AMA", "ev_age_gate"), ("ev_gate", "ev_age_gate")]:
        d = bootstrap_diff(ds.y, ds.unit, [preds[(a, s)] for s in seeds], [preds[(b, s)] for s in seeds], B=1000, seed=1)
        boot.append(dict(dataset=name, comparison=f"{b} - {a}", **d)); log(name, b, "-", a, {k: round(v, 4) for k, v in d.items()})
        append(boot, "exp35_age_gate_bootstrap.csv")
log("done")
