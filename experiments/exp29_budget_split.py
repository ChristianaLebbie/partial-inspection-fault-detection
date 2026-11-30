"""Strengthening study F, final variant (for the papers): split the false-alarm budget between a fast current-readings
model and a history model, fixed in advance, on MetroPT-3.

Alarm = current model above its threshold OR history model above its threshold. The thresholds are set on the
calibration normals only: the budget B (1 or 5 false alarms per day) is split as share s for the current model and
(1 - s) for the history model, s in {1.0 (current only), 0.9, 0.8, 0.5}; then both rates are lowered together until the
union of alarms on the calibration normals meets B. No test window influences any choice. History models: AMA and
AMA with normal-history augmentation (weight 0.5). Same protocol as exp16 / exp27.

Out: results/exp29_budget_split.csv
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

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 4)))


def augment(F, y, unit, fit, seed, w=0.5):
    r = np.random.default_rng(seed); hcols = [c for c in F.columns if c.startswith("last_")]
    Ff = F.iloc[fit]; yf = y[fit]; uf = unit[fit]; pos = np.where(yf == 1)[0]; neg = np.where(yf == 0)[0]
    by = pd.Series(neg).groupby(uf[neg]).apply(lambda s: s.to_numpy()).to_dict()
    donors = np.array([r.choice(by[uf[i]]) if uf[i] in by else r.choice(neg) for i in pos])
    c = Ff.iloc[pos].copy(); c[hcols] = Ff.iloc[donors][hcols].to_numpy()
    return pd.concat([Ff, c], ignore_index=True), np.concatenate([yf, np.ones(len(pos), int)]), np.concatenate([np.ones(len(Ff)), np.full(len(pos), w)])


def fitp(Ftr, ytr, Fte, seed, sw=None):
    m = xgb.XGBClassifier(**PARAMS, random_state=seed); m.fit(Ftr, ytr, sample_weight=sw)
    return m.predict_proba(Fte)[:, 1]


def union_thresholds(pc_cur, pc_his, n_allowed, share):
    """Thresholds (t_cur, t_his) such that the union of calibration alarms is at most n_allowed, with the budget split
    share : (1 - share), scaled down together until the union fits."""
    for scale in np.linspace(1, 0, 201):
        k_c = int(np.floor(n_allowed * share * scale)); k_h = int(np.floor(n_allowed * (1 - share) * scale))
        t_c = np.sort(pc_cur)[::-1][k_c] if k_c < len(pc_cur) else -np.inf
        t_h = np.sort(pc_his)[::-1][k_h] if k_h < len(pc_his) else -np.inf
        if share == 1.0:
            t_h = np.inf
        if ((pc_cur > t_c) | (pc_his > t_h)).sum() <= n_allowed:
            return t_c, t_h
    return np.inf, np.inf


ds = load_metropt(); start = ds.meta["start"]; Fl = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ds.meta["failures"]]
mids = [Fl[k][1] + (Fl[k + 1][0] - Fl[k][1]) / 2 for k in range(3)]
blocks = {"F2": (mids[0], mids[1], Fl[1]), "F3": (mids[1], mids[2], Fl[2]), "F4": (mids[2], start.max() + pd.Timedelta("1h"), Fl[3])}
WIN = pd.Timedelta("10min"); rows = []
for seed in range(5):
    X = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups); H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    for ev, (a, b, (la, lb)) in blocks.items():
        tr = np.where(start < a)[0]; te = np.where((start >= a) & (start < b))[0]
        trn = tr[ds.y[tr] == 0]; cut = start.iloc[trn].quantile(0.8)
        cal = trn[(start.iloc[trn] >= cut).to_numpy()]; fit = np.setdiff1d(tr, cal)
        cal_days = (start.iloc[cal].max() - start.iloc[cal].min() + WIN).total_seconds() / 86400
        te_days = (start.iloc[te].max() - start.iloc[te].min() + WIN).total_seconds() / 86400
        st = start.iloc[te].reset_index(drop=True); yt = ds.y[te]
        leak = ((st + WIN > la) & (st <= lb)).to_numpy() & (yt == 1); idx = np.concatenate([cal, te])
        Fc = build_features("current", X, H, ds.static, fit); Fa = build_features("cur_last", X, H, ds.static, fit)
        pcur = fitp(Fc.iloc[fit], ds.y[fit], Fc.iloc[idx], seed)
        his = {"AMA": fitp(Fa.iloc[fit], ds.y[fit], Fa.iloc[idx], seed)}
        Ftr, ytr, sw = augment(Fa, ds.y, ds.unit, fit, seed); his["AMA+aug"] = fitp(Ftr, ytr, Fa.iloc[idx], seed, sw)
        for hname, phis in his.items():
            for share in (1.0, 0.9, 0.8, 0.5):
                for target in (1.0, 5.0):
                    n_allowed = int(round(target * cal_days))
                    tc, th = union_thresholds(pcur[:len(cal)], phis[:len(cal)], n_allowed, share)
                    al = (pcur[len(cal):] > tc) | (phis[len(cal):] > th)
                    hit = np.where(al & leak)[0]
                    delay = ((st.iloc[hit[0]] + WIN - la).total_seconds() / 60) if len(hit) else np.nan
                    rows.append(dict(event=ev, seed=seed, history=hname, share_current=share, FA_target_per_day=target,
                                     detected=int(len(hit) > 0), delay_min=max(delay, 0) if len(hit) else np.nan,
                                     FA_per_day=(al & (yt == 0)).sum() / te_days,
                                     leak_windows_flagged=al[leak].mean()))
        log(ev, seed, "done"); append(rows, "exp29_budget_split.csv")
log("done")
