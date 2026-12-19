"""PILOT (18 Dec 2026): inspection-aware combination of a current-readings expert and a history expert.

Motivation (thesis findings): history (AMA) raises hidden-fault recall (about 20% -> 43%) but lowers
visible-fault recall (about 80% -> 69%); current readings alone are best for visible faults. Which expert
to trust depends on what the inspection measured, which is known at inspection time.

Method
  expert C : XGBoost on current readings only (missing left missing)
  expert H : XGBoost on AMA (current + last earlier reading of every sensor)
  router   : learned on the TRAINING machines only, from the experts' inner out-of-fold scores:
             router_lr  - logistic regression on [logit pC, logit pH, inspection group one-hot,
                          logit pC x group, logit pH x group]
             router_xgb - shallow XGBoost (depth 2) on [logit pC, logit pH, sensor-measured mask, age of
                          every sensor's last reading]
  avg      : mean of the two logits (no learning; reference)
Protocol: identical to exp41 (realistic schedule seeds 0-9, 5-fold machine-grouped CV, threshold at
1 false alarm per 100 normal records from inner out-of-fold scores of the training machines only).
The router's own inner scores are cross-fitted over the same inner folds, so the threshold never sees test data.

Run:  python experiments/exp46_pilot_router.py      Out: results/exp46_pilot_router.csv, predictions/exp46_*.npz
"""
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import build_features
from pfi.evaluate import fit_predict, XGB
from pfi.runner import append, log, PRED

NJOBS = int(os.environ.get("NJOBS", 2))
SEEDS = [int(s) for s in os.environ.get("SEEDS", ",".join(map(str, range(10)))).split(",")]
PARAMS = dict(XGB, n_jobs=NJOBS)
FA = 1.0
CAUSAL = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}
GROUPS = ["A", "B", "C"]

ds = load_ai4i(); y, unit = ds.y, ds.unit; n = len(y)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def splits(seed):
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in outer.split(np.zeros(n), y, unit):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(tr, y[tr], unit[tr]))
        yield tr, te, inner


def router_feats(kind, pc, ph, idx, sch, X, H):
    zc, zh = logit(pc), logit(ph)
    if kind == "lr":
        g = np.stack([(sch[idx] == k).astype(float) for k in GROUPS], 1)
        return np.column_stack([zc, zh, g, zc[:, None] * g, zh[:, None] * g])
    m = (~X.iloc[idx].isna()).to_numpy(float)
    age = H.iloc[idx][[c for c in H.columns if c.startswith("stale_")]].to_numpy(float)
    return np.column_stack([zc, zh, m, np.nan_to_num(age, nan=-1)])


def router_fit_predict(kind, Ftr, ytr, Fte, seed):
    if kind == "lr":
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
        m = LogisticRegression(C=1.0, max_iter=2000).fit((Ftr - mu) / sd, ytr)
        return m.predict_proba((Fte - mu) / sd)[:, 1]
    m = xgb.XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.9,
                          eval_metric="logloss", verbosity=0, n_jobs=NJOBS, tree_method="hist", random_state=seed)
    m.fit(Ftr, ytr)
    return m.predict_proba(Fte)[:, 1]


def evaluate(p, fold, inner_out, sch):
    hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch); mode = ds.meta["mode"]
    fully = np.array([h and not (CAUSAL[m] & set(ds.groups[g])) for h, m, g in zip(hid, mode, sch)])
    normal = y == 0; alarm = np.zeros(n, bool)
    for k, (tr, ip) in enumerate(inner_out):
        thr = np.quantile(ip[y[tr] == 0], 1 - FA / 100, method="higher"); alarm[fold == k] = p[fold == k] > thr
    keep_h = hid | normal
    return dict(PR_AUC=average_precision_score(y, p), PR_AUC_hidden=average_precision_score(y[keep_h], p[keep_h]),
                recall_all=alarm[y == 1].mean(), recall_hidden=alarm[hid].mean(),
                recall_fully=alarm[fully].mean(), recall_visible=alarm[vis].mean(),
                FA_realised_per100=100 * alarm[normal].mean()), alarm


ALL = []
for seed in SEEDS:
    t0 = time.time()
    sch = np.asarray(ai4i_realistic(ds, 100 + seed)); X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    FC = build_features("current", X, H, ds.static, None)
    FH = build_features("cur_last", X, H, ds.static, None)
    P = {k: np.full(n, np.nan) for k in ["current", "AMA", "avg", "router_lr", "router_xgb", "AMA_pergroup", "AMA_groupcal", "avg_groupcal"]}
    fold = np.full(n, -1); INNER = {k: [] for k in P}
    for f, (tr, te, inner) in enumerate(splits(seed)):
        fold[te] = f
        pc_te = fit_predict(FC.iloc[tr], y[tr], FC.iloc[te], seed, PARAMS)[0]
        ph_te = fit_predict(FH.iloc[tr], y[tr], FH.iloc[te], seed, PARAMS)[0]
        ipc, iph = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
        for a, b in inner:
            ipc[b] = fit_predict(FC.iloc[tr[a]], y[tr[a]], FC.iloc[tr[b]], seed, PARAMS)[0]
            iph[b] = fit_predict(FH.iloc[tr[a]], y[tr[a]], FH.iloc[tr[b]], seed, PARAMS)[0]
        P["current"][te], P["AMA"][te] = pc_te, ph_te
        INNER["current"].append((tr, ipc)); INNER["AMA"].append((tr, iph))
        sig = lambda z: 1 / (1 + np.exp(-z))
        P["avg"][te] = sig((logit(pc_te) + logit(ph_te)) / 2)
        INNER["avg"].append((tr, sig((logit(ipc) + logit(iph)) / 2)))
        for kind in ["lr", "xgb"]:
            Rtr = router_feats(kind, ipc, iph, tr, sch, X, H)
            Rte = router_feats(kind, pc_te, ph_te, te, sch, X, H)
            P[f"router_{kind}"][te] = router_fit_predict(kind, Rtr, y[tr], Rte, seed)
            irp = np.full(len(tr), np.nan)          # cross-fitted router scores for the threshold
            for a, b in inner:
                irp[b] = router_fit_predict(kind, Rtr[a], y[tr][a], Rtr[b], seed)
            INNER[f"router_{kind}"].append((tr, irp))
        # one AMA model per inspection group (each group measures different sensors)
        pg_te, ipg = np.full(len(te), np.nan), np.full(len(tr), np.nan)
        for g in GROUPS:
            gtr, gte = sch[tr] == g, sch[te] == g
            pg_te[gte] = fit_predict(FH.iloc[tr[gtr]], y[tr[gtr]], FH.iloc[te[gte]], seed, PARAMS)[0]
            for a, b in inner:
                a2, b2 = a[gtr[a]], b[gtr[b]]
                ipg[b2] = fit_predict(FH.iloc[tr[a2]], y[tr[a2]], FH.iloc[tr[b2]], seed, PARAMS)[0]
        P["AMA_pergroup"][te] = pg_te; INNER["AMA_pergroup"].append((tr, ipg))
        # group calibration: score = share of the training machines' normal records of the same inspection
        # group (inner out-of-fold scores) that score lower -> equal false-alarm rate in every group
        def gcal(s_tr, s_x, idx_x):
            out = np.full(len(s_x), np.nan)
            for g in GROUPS:
                ref = np.sort(s_tr[(sch[tr] == g) & (y[tr] == 0)]); k = sch[idx_x] == g
                out[k] = np.searchsorted(ref, s_x[k], side="left") / len(ref) + 1e-6 * s_x[k]
            return out
        P["AMA_groupcal"][te] = gcal(iph, ph_te, te); INNER["AMA_groupcal"].append((tr, gcal(iph, iph, tr)))
        sa_tr = sig((logit(ipc) + logit(iph)) / 2)
        P["avg_groupcal"][te] = gcal(sa_tr, P["avg"][te], te); INNER["avg_groupcal"].append((tr, gcal(sa_tr, sa_tr, tr)))
    for m in P:
        res, alarm = evaluate(P[m], fold, INNER[m], sch)
        np.savez_compressed(PRED / f"exp46_{m}_s{seed}.npz", p=P[m], fold=fold, alarm=alarm)
        ALL.append(dict(seed=seed, input=m, **res))
        log(seed, m, {k: round(float(v), 3) for k, v in res.items()})
    append(ALL, "exp46_pilot_router.csv")
    log(seed, "seconds", round(time.time() - t0))
log("done")
