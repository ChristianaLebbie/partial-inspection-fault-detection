"""NEW METHOD (18 Dec 2026): evidence-aware routing between a current-readings expert and a history expert.

Built directly on the thesis findings:
  (a) history raises hidden-fault recall but lowers visible-fault recall (Ch4)  -> two experts;
  (b) which reading carries evidence depends on what the inspection measured (Ch4) -> route on the inspection;
  (c) an old reading keeps a sensor- and age-dependent share of its fault evidence (Ch5) -> route on evidence.

  expert C : XGBoost on current readings (missing left missing) + static features
  expert H : XGBoost on evidence-gated history (static evidence gate, Algorithm 1; = AMA when every sensor passes)
  router   : logistic regression trained on the TRAINING machines' inner out-of-fold expert scores, with features
             zC, zH (logit scores), inspection-group one-hot, zC x group, zH x group (= router_lr of exp46), plus
             E_hist = sum over UNMEASURED sensors of the evidence kept by their last reading at its age
                      (Ê_j(age bucket) estimated on training records only, as the age gate of pfi.strong),
             E_cur  = sum over MEASURED sensors of their single-sensor separation S_j (training records only),
             zH x E_hist, zC x E_cur.
  The router's own inner scores are cross-fitted on the same inner folds, so the alarm threshold never sees test data.

Protocol: identical to exp41 (AI4I-PMDI realistic schedules, seeds 0-9) and exp44 (C-MAPSS random mix, seeds 0-2,
FD002 normalised within operating condition with training statistics): 5-fold machine-grouped CV, threshold at
1 false alarm per 100 normal records from inner out-of-fold scores of training machines only.

Run:  DATA=ai4i|fd001|fd002 SEEDS=0,1 python experiments/exp47_evidence_router.py
Out:  results/exp47_<data>.csv, results/predictions/exp47_<data>_<method>_s<seed>.npz
"""
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import condition_normalise, _cols
from pfi.strong import kept_sensors, _sep, AGE_BUCKETS
from pfi.evaluate import fit_predict, XGB
from pfi.runner import append, log, PRED

NJOBS = int(os.environ.get("NJOBS", 2)); DATA = os.environ.get("DATA", "ai4i")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4,5,6,7,8,9" if DATA == "ai4i" else "0,1,2").split(",")]
PARAMS = dict(XGB, n_jobs=NJOBS); FA = 1.0
CAUSAL = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}

if DATA == "ai4i":
    ds = load_ai4i(); static = ds.static.astype(float)
else:
    ds = load_cmapss(DATA.upper()); static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
MULTI = DATA == "fd002"; y, unit = ds.y, ds.unit; n = len(y); GROUPS = list(ds.groups)
S = list(ds.X.columns)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-z))


def splits(seed):
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in outer.split(np.zeros(n), y, unit):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(tr, y[tr], unit[tr]))
        yield tr, te, inner


def evidence_maps(X, H, rows):
    """S_j of each sensor's current value, and Ê_j(age bucket) of its last reading; training rows only."""
    s_cur, e_age = {}, {}
    for c in S:
        x = X[c].to_numpy(float); h = H[f"last_{c}"].to_numpy(float); a = H[f"stale_{c}"].to_numpy(float)
        r = rows[~np.isnan(x[rows])]; s = _sep(x[r], y[r]); s_cur[c] = 0.0 if np.isnan(s) else s
        both = rows[~np.isnan(x[rows]) & ~np.isnan(h[rows])]
        sc, sl = _sep(x[both], y[both]), _sep(h[both], y[both])
        e_all = (sl / sc) if (not np.isnan(sc) and sc > 0.02 and not np.isnan(sl)) else 1.0
        for lo, hi in AGE_BUCKETS:
            b = both[(a[both] >= lo) & (a[both] <= hi)]
            sc_b, sl_b = (_sep(x[b], y[b]), _sep(h[b], y[b])) if len(b) >= 30 else (np.nan, np.nan)
            e = (sl_b / sc_b) if (not np.isnan(sc_b) and sc_b > 0.02 and not np.isnan(sl_b)) else e_all
            e_age[(c, lo, hi)] = float(np.clip(e, 0, 1.5))
    return s_cur, e_age


def evidence_feats(X, H, maps):
    s_cur, e_age = maps
    meas = ~X[S].isna().to_numpy(); Ecur = (meas * np.array([s_cur[c] for c in S])).sum(1)
    Eh = np.zeros(n)
    for j, c in enumerate(S):
        a = H[f"stale_{c}"].to_numpy(float); has = ~np.isnan(H[f"last_{c}"].to_numpy(float)) & ~meas[:, j]
        for lo, hi in AGE_BUCKETS:
            k = has & (a >= lo) & (a <= hi); Eh[k] += e_age[(c, lo, hi)] * s_cur[c]
    return Ecur, Eh


def router_X(kind, pc, ph, idx, sch, Ecur, Eh):
    zc, zh = logit(pc), logit(ph); g = np.stack([(sch[idx] == k).astype(float) for k in GROUPS], 1)
    F = [zc, zh, g, zc[:, None] * g, zh[:, None] * g]
    if kind == "evidence":
        F += [Ecur[idx], Eh[idx], zh * Eh[idx], zc * Ecur[idx]]
    return np.column_stack(F)


def lr_fit_predict(Ftr, ytr, Fte):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
    return LogisticRegression(C=1.0, max_iter=3000).fit((Ftr - mu) / sd, ytr).predict_proba((Fte - mu) / sd)[:, 1]


def evaluate(p, fold, inner_out, sch):
    normal = y == 0; alarm = np.zeros(n, bool); thr = []
    for k, (tr, ip) in enumerate(inner_out):
        t = np.quantile(ip[y[tr] == 0], 1 - FA / 100, method="higher"); thr.append(t); alarm[fold == k] = p[fold == k] > t
    res = dict(PR_AUC=average_precision_score(y, p), recall_all=alarm[y == 1].mean(), FA_realised_per100=100 * alarm[normal].mean())
    if DATA == "ai4i":
        hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch); mode = ds.meta["mode"]
        fully = np.array([h and not (CAUSAL[m] & set(ds.groups[g])) for h, m, g in zip(hid, mode, sch)])
        res.update(recall_hidden=alarm[hid].mean(), recall_fully=alarm[fully].mean(), recall_visible=alarm[vis].mean())
    return res, alarm, np.array(thr)


ALL = []
METHODS = ["current", "AMA", "ev_gate", "router_basic", "router_evidence"]
for seed in SEEDS:
    t0 = time.time()
    sch = np.asarray(ai4i_realistic(ds, 100 + seed) if DATA == "ai4i" else random_mix(ds, 100 + seed))
    X0 = apply_schedule(ds.X, sch, ds.groups)
    P = {m: np.full(n, np.nan) for m in METHODS}; fold = np.full(n, -1); INNER = {m: [] for m in METHODS}
    for f, (tr, te, inner) in enumerate(splits(seed)):
        fold[te] = f
        X = condition_normalise(X0, ds.static["cond"].to_numpy(), tr) if MULTI else X0
        H = past_features(X, unit, ds.order, stats=("last", "stale"))
        FC = pd.concat([X, static], axis=1)
        FA_ = pd.concat([X, _cols(H, "last", S), static], axis=1)
        FE = pd.concat([X, _cols(H, "last", kept_sensors(X, H, y, tr)), static], axis=1)
        out = {}
        for name, F in (("current", FC), ("AMA", FA_), ("ev_gate", FE)):
            pte = fit_predict(F.iloc[tr], y[tr], F.iloc[te], seed, PARAMS)[0]
            ip = np.full(len(tr), np.nan)
            for a, b in inner:
                ip[b] = fit_predict(F.iloc[tr[a]], y[tr[a]], F.iloc[tr[b]], seed, PARAMS)[0]
            P[name][te] = pte; INNER[name].append((tr, ip)); out[name] = (pte, ip)
        Ecur, Eh = evidence_feats(X, H, evidence_maps(X, H, tr))
        (pc, ipc), (ph, iph) = out["current"], out["ev_gate"]
        for kind in ("basic", "evidence"):
            Rtr = router_X(kind, ipc, iph, tr, sch, Ecur, Eh); Rte = router_X(kind, pc, ph, te, sch, Ecur, Eh)
            P[f"router_{kind}"][te] = lr_fit_predict(Rtr, y[tr], Rte)
            irp = np.full(len(tr), np.nan)
            for a, b in inner:
                irp[b] = lr_fit_predict(Rtr[a], y[tr][a], Rtr[b])
            INNER[f"router_{kind}"].append((tr, irp))
    for m in METHODS:
        res, alarm, thr = evaluate(P[m], fold, INNER[m], sch)
        np.savez_compressed(PRED / f"exp47_{DATA}_{m}_s{seed}.npz", p=P[m], fold=fold, alarm=alarm, thr=thr)
        ALL.append(dict(data=DATA, seed=seed, method=m, **res))
        log(DATA, seed, m, {k: round(float(v), 3) for k, v in res.items()})
    append(ALL, f"exp47_{DATA}.csv"); log(DATA, seed, "seconds", round(time.time() - t0))
log("done")
