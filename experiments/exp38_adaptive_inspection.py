"""New approach for the paper (try 2): choose WHICH sensor group to inspect, using how fast each sensor's fault
evidence fades with the age of its last reading (evidence-aware inspection scheduling).

Leakage-free design (AI4I-PMDI, per seed):
  * Units are split at random into a policy half (60 machines) and an evaluation half (60 machines).
  * On the policy half only, under a random schedule, the evidence kept by a sensor's last reading is estimated per
    age bucket, E_j(age) = S(last reading of that age) / S(current reading), with S = 2|AUC - 0.5| (labels of the
    policy half only), and S_j = S(current reading) measures how informative the sensor is.
  * Evidence-aware policy (greedy; and a proportional variant that picks each group with probability
    proportional to its value, so every group is still measured; both fixed before the five-seed run), applied to every machine in time order with no labels and no future data: at each
    inspection measure the group g maximising  sum_{j in g} S_j * (1 - E_j(age_j)),  i.e. the group whose sensors have
    lost the most fault evidence since they were last read (never-read sensors count as fully lost).
  * Same budget for every schedule: one group per inspection. Compared: random, round robin, the thesis's realistic
    schedule, the evidence-aware policy; the benchmark's published schedule (faults placed under their revealing
    control, which uses labels) is shown only as an upper reference.
  * Evaluation on the evaluation half only: grouped 5-fold CV over its machines, XGBoost with current readings,
    AMA and the evidence gate; PR-AUC and recall at 1 false alarm per 100 normal records (threshold from inner
    out-of-fold scores of training machines), overall and per failure type. Paired bootstrap over machines.
Out: results/exp38_adaptive_inspection.csv, results/exp38_adaptive_inspection_bootstrap.csv
"""
import sys
from pathlib import Path
from dataclasses import replace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, ai4i_published, random_mix, round_robin, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong, _sep, AGE_BUCKETS
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 4)))
SEEDS = list(range(int(os.environ.get("SEED_START", 0)), int(os.environ.get("SEED_START", 0)) + int(os.environ.get("NSEEDS", 5))))
TAG = os.environ.get("OUT_TAG", "")
ds = load_ai4i(); S_LIST = list(ds.X.columns); G = ds.groups


def subset(d, idx):
    meta = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(d.y) else v) for k, v in d.meta.items()}
    return replace(d, X=d.X.iloc[idx].reset_index(drop=True), y=d.y[idx], unit=d.unit[idx], order=d.order[idx],
                   static=d.static.iloc[idx].reset_index(drop=True), meta=meta)


def bucket(a):
    for k, (lo, hi) in enumerate(AGE_BUCKETS):
        if lo <= a <= hi:
            return k
    return len(AGE_BUCKETS) - 1


def learn_policy(rows, seed):
    """Per-sensor informativeness S_j and evidence kept E_j(bucket), from the policy half under a random schedule."""
    sch = random_mix(ds, 500 + seed); X = apply_schedule(ds.X, sch, G)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    S, E = {}, {}
    for j in S_LIST:
        x = X[j].to_numpy(float); h = H[f"last_{j}"].to_numpy(float); a = H[f"stale_{j}"].to_numpy(float)
        base = rows[~np.isnan(x[rows])]
        S[j] = np.nan_to_num(_sep(x[base], ds.y[base]))
        E[j] = []
        for lo, hi in AGE_BUCKETS:
            r = rows[~np.isnan(x[rows]) & ~np.isnan(h[rows]) & (a[rows] >= lo) & (a[rows] <= hi)]
            sc, sl = _sep(x[r], ds.y[r]), _sep(h[r], ds.y[r])
            E[j].append(float(np.clip(sl / sc, 0, 1)) if (sc == sc and sl == sl and sc > 0.02) else 0.5)
    return S, E


def evidence_schedule(S, E, seed, proportional=False):
    r = np.random.default_rng(seed); s = np.empty(len(ds.y), dtype=object); g = list(G)
    for u in np.unique(ds.unit):
        idx = np.where(ds.unit == u)[0]; idx = idx[np.lexsort((idx, ds.order[idx]))]
        last = {j: None for j in S_LIST}
        for t, i in enumerate(idx):
            def lost(j):
                if last[j] is None:
                    return S[j]
                return S[j] * (1 - E[j][bucket(t - last[j])])
            val = np.array([sum(lost(j) for j in G[k]) for k in g]) + r.uniform(0, 1e-9, len(g))
            pick = g[int(r.choice(len(g), p=val / val.sum()))] if proportional else g[int(np.argmax(val))]; s[i] = pick
            for j in G[pick]:
                last[j] = t
    return s.astype(str)


def alarms(res, y, target=1.0):
    a = np.zeros(len(y), bool)
    for inn in res["inner"]:
        t = np.quantile(inn["p"][y[inn["idx"]] == 0], 1 - target / 100, method="higher")
        a[inn["test"]] = res["p"][inn["test"]] > t
    return a


rows, preds, boot = [], {}, []
for seed in SEEDS:
    units = np.unique(ds.unit); r = np.random.default_rng(1000 + seed); r.shuffle(units)
    pol_u, ev_u = units[:len(units) // 2], units[len(units) // 2:]
    pol_rows = np.where(np.isin(ds.unit, pol_u))[0]; ev_rows = np.where(np.isin(ds.unit, ev_u))[0]
    S, E = learn_policy(pol_rows, seed)
    log(seed, "S", {j: round(S[j], 3) for j in S_LIST}, "E", {j: [round(e, 2) for e in E[j]] for j in S_LIST})
    schedules = {"random": random_mix(ds, 100 + seed), "round robin": round_robin(ds, 100 + seed),
                 "realistic (thesis)": ai4i_realistic(ds, 100 + seed), "evidence-aware": evidence_schedule(S, E, seed),
                 "evidence-aware (proportional)": evidence_schedule(S, E, seed, proportional=True),
                 "published (uses labels, reference)": ai4i_published(ds)}
    sub = subset(ds, ev_rows); mode = np.asarray(ds.meta["mode"])[ev_rows]
    for sname, sch in schedules.items():
        share = {g: float(np.mean(sch[ev_rows] == g)) for g in G}
        X = apply_schedule(ds.X, sch, G).iloc[ev_rows].reset_index(drop=True)
        H = past_features(X, sub.unit, sub.order, stats=("last", "stale"))
        for rep in ("current", "AMA", "ev_gate"):
            b = (lambda tr, rep=rep: build_features("cur_last" if rep == "AMA" else "current", X, H, sub.static, tr)) \
                if rep != "ev_gate" else (lambda tr: build_strong("ev_gate", X, H, sub.static, sub.y, tr))
            res = cv_predict(sub, b, seed, inner=True, params=PARAMS); p = res["p"]; preds[(sname, rep, seed)] = p
            al = alarms(res, sub.y); pos = sub.y == 1
            row = dict(seed=seed, schedule=sname, input=rep, PR_AUC=average_precision_score(sub.y, p),
                       recall=al[pos].mean(), FA_per100=100 * al[sub.y == 0].mean(), **{f"share_{g}": v for g, v in share.items()})
            for m in ["HDF", "PWF", "OSF", "TWF", "RNF"]:
                mm = pos & (mode == m)
                if mm.any():
                    row[f"recall_{m}"] = al[mm].mean()
            rows.append(row); log(seed, sname, rep, round(row["PR_AUC"], 4), "recall", round(row["recall"], 3), share)
        append(rows, f"exp38_adaptive_inspection{TAG}.csv")
    sub_y, sub_u = sub.y, sub.unit
    for rep in ("AMA", "ev_gate"):
        for pol in ("evidence-aware", "evidence-aware (proportional)"):
            for base in ("random", "round robin", "realistic (thesis)"):
                d = bootstrap_diff(sub_y, sub_u, [preds[(base, rep, seed)]], [preds[(pol, rep, seed)]], B=1000, seed=1)
                boot.append(dict(seed=seed, input=rep, comparison=f"{pol} - {base}", **d))
    append(boot, f"exp38_adaptive_inspection_bootstrap{TAG}.csv")
log("done")
