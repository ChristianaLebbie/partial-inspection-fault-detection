"""Strengthening study F, variants (for the papers): keep the earlier alarms of normal-history augmentation without
losing ranking quality on MetroPT-3. Same protocol as exp27 (MetroPT-3 event by event, five schedules).

Variants
  AMA                      reference
  AMA+aug w                augmentation copies with sample weight w (0.2, 0.5; 1.0 = exp27)
  avg(current, AMA)        mean of the two models' probabilities (one score, one threshold)
  avg(current, AMA+aug0.5) the same with the augmented history model
All thresholds come from the calibration normals of the fitting period (1 or 5 false alarms per day).

Out: results/exp28_onset_variants.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score
from pfi.data import load_metropt
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.evaluate import XGB
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 2)))


def augment(F, y, unit, fit, seed, w):
    r = np.random.default_rng(seed)
    hcols = [c for c in F.columns if c.startswith("last_")]
    Ff = F.iloc[fit]; yf = y[fit]; uf = unit[fit]
    pos = np.where(yf == 1)[0]; neg = np.where(yf == 0)[0]
    by_unit = pd.Series(neg).groupby(uf[neg]).apply(lambda s: s.to_numpy()).to_dict()
    donors = np.array([r.choice(by_unit[uf[i]]) if uf[i] in by_unit else r.choice(neg) for i in pos])
    copy = Ff.iloc[pos].copy(); copy[hcols] = Ff.iloc[donors][hcols].to_numpy()
    sw = np.concatenate([np.ones(len(Ff)), np.full(len(pos), w)])
    return pd.concat([Ff, copy], ignore_index=True), np.concatenate([yf, np.ones(len(pos), int)]), sw


def fitp(Ftr, ytr, Fte, seed, sw=None):
    m = xgb.XGBClassifier(**PARAMS, random_state=seed); m.fit(Ftr, ytr, sample_weight=sw)
    return m.predict_proba(Fte)[:, 1]


ds = load_metropt(); start = ds.meta["start"]; Fl = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ds.meta["failures"]]
mids = [Fl[k][1] + (Fl[k + 1][0] - Fl[k][1]) / 2 for k in range(3)]
blocks = {"F2": (mids[0], mids[1], Fl[1]), "F3": (mids[1], mids[2], Fl[2]), "F4": (mids[2], start.max() + pd.Timedelta("1h"), Fl[3])}
WIN = pd.Timedelta("10min"); rows = []
for seed in range(5):
    X = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    for ev, (a, b, (la, lb)) in blocks.items():
        tr = np.where(start < a)[0]; te = np.where((start >= a) & (start < b))[0]
        trn = tr[ds.y[tr] == 0]; cut = start.iloc[trn].quantile(0.8)
        cal = trn[(start.iloc[trn] >= cut).to_numpy()]; fit = np.setdiff1d(tr, cal)
        cal_days = (start.iloc[cal].max() - start.iloc[cal].min() + WIN).total_seconds() / 86400
        te_days = (start.iloc[te].max() - start.iloc[te].min() + WIN).total_seconds() / 86400
        st = start.iloc[te].reset_index(drop=True); yt = ds.y[te]
        leak = ((st + WIN > la) & (st <= lb)).to_numpy() & (yt == 1)
        ev_idx = np.concatenate([cal, te])
        Fc = build_features("current", X, H, ds.static, fit); Fa = build_features("cur_last", X, H, ds.static, fit)
        s = {"current": fitp(Fc.iloc[fit], ds.y[fit], Fc.iloc[ev_idx], seed),
             "AMA": fitp(Fa.iloc[fit], ds.y[fit], Fa.iloc[ev_idx], seed)}
        for w in (0.2, 0.5):
            Ftr, ytr, sw = augment(Fa, ds.y, ds.unit, fit, seed, w)
            s[f"AMA+aug{w}"] = fitp(Ftr, ytr, Fa.iloc[ev_idx], seed, sw)
        s["avg(current, AMA)"] = (s["current"] + s["AMA"]) / 2
        s["avg(current, AMA+aug0.5)"] = (s["current"] + s["AMA+aug0.5"]) / 2
        for name, p_all in s.items():
            pc, pt = p_all[:len(cal)], p_all[len(cal):]
            for target in (1.0, 5.0):
                rate = min(1.0, target * cal_days / len(cal))
                thr = np.quantile(pc, 1 - rate, method="higher"); al = pt > thr
                hit = np.where(al & leak)[0]
                delay = ((st.iloc[hit[0]] + WIN - la).total_seconds() / 60) if len(hit) else np.nan
                rows.append(dict(event=ev, seed=seed, method=name, FA_target_per_day=target,
                                 PR_AUC=average_precision_score(yt, pt), detected=int(len(hit) > 0),
                                 delay_min=max(delay, 0) if len(hit) else np.nan, FA_per_day=(al & (yt == 0)).sum() / te_days))
        log(ev, seed, "done")
        append(rows, "exp28_onset_variants.csv")
log("done")
