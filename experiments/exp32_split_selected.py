"""Strengthening (for the papers): the split alarm rule with its budget share CHOSEN ON EARLIER DATA, MetroPT-3.

For the test leak F_k (k = 3, 4) the share s in {1.0, 0.9, 0.8, 0.5} is chosen on a validation block built from the
training period only: models are fitted on data before the previous leak's block, the threshold is calibrated on
the most recent 20% of those normal windows, and the share that gives the shortest delay for the previous leak (at
1 false alarm per day; ties broken towards the larger current-model share) is kept. F2 has no earlier leak with a
usable training period (only F1, at the start of the record), so it uses the default share 0.9 fixed in advance.
The chosen share is then applied, with models refitted on all data before the test block, exactly as in exp29.

Out: results/exp32_split_selected.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import xgboost as xgb
from pfi.data import load_metropt
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.evaluate import XGB
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=2); SHARES = (1.0, 0.9, 0.8, 0.5); WIN = pd.Timedelta("10min")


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


def thresholds(pc_cur, pc_his, n_allowed, share):
    for scale in np.linspace(1, 0, 201):
        k_c = int(np.floor(n_allowed * share * scale)); k_h = int(np.floor(n_allowed * (1 - share) * scale))
        t_c = np.sort(pc_cur)[::-1][k_c] if k_c < len(pc_cur) else -np.inf
        t_h = np.inf if share == 1.0 else (np.sort(pc_his)[::-1][k_h] if k_h < len(pc_his) else -np.inf)
        if ((pc_cur > t_c) | (pc_his > t_h)).sum() <= n_allowed:
            return t_c, t_h
    return np.inf, np.inf


def evaluate_block(X, H, ds, start, a, b, la, lb, seed, shares):
    """Fit on data before a, calibrate on the last 20% of normal training windows, test on [a, b) with leak (la, lb).
    Returns {share: (detected, delay_min, FA_per_day)} at 1 false alarm per day."""
    tr = np.where(start < a)[0]; te = np.where((start >= a) & (start < b))[0]
    trn = tr[ds.y[tr] == 0]; cut = start.iloc[trn].quantile(0.8)
    cal = trn[(start.iloc[trn] >= cut).to_numpy()]; fit = np.setdiff1d(tr, cal)
    if ds.y[fit].sum() == 0:
        return None
    cal_days = (start.iloc[cal].max() - start.iloc[cal].min() + WIN).total_seconds() / 86400
    te_days = (start.iloc[te].max() - start.iloc[te].min() + WIN).total_seconds() / 86400
    st = start.iloc[te].reset_index(drop=True); yt = ds.y[te]
    leak = ((st + WIN > la) & (st <= lb)).to_numpy() & (yt == 1); idx = np.concatenate([cal, te])
    Fc = build_features("current", X, H, ds.static, fit); Fa = build_features("cur_last", X, H, ds.static, fit)
    pcur = fitp(Fc.iloc[fit], ds.y[fit], Fc.iloc[idx], seed)
    Ftr, ytr, sw = augment(Fa, ds.y, ds.unit, fit, seed); phis = fitp(Ftr, ytr, Fa.iloc[idx], seed, sw)
    out = {}
    for s in shares:
        tc, th = thresholds(pcur[:len(cal)], phis[:len(cal)], int(round(cal_days)), s)
        al = (pcur[len(cal):] > tc) | (phis[len(cal):] > th); hit = np.where(al & leak)[0]
        delay = ((st.iloc[hit[0]] + WIN - la).total_seconds() / 60) if len(hit) else np.nan
        out[s] = (int(len(hit) > 0), max(delay, 0) if len(hit) else np.nan, (al & (yt == 0)).sum() / te_days)
    return out


ds = load_metropt(); start = ds.meta["start"]; Fl = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ds.meta["failures"]]
mids = [Fl[k][1] + (Fl[k + 1][0] - Fl[k][1]) / 2 for k in range(3)]
blocks = {"F2": (mids[0], mids[1], Fl[1]), "F3": (mids[1], mids[2], Fl[2]), "F4": (mids[2], start.max() + pd.Timedelta("1h"), Fl[3])}
prev = {"F3": "F2", "F4": "F3"}
rows = []
for seed in range(5):
    X = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups); H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    for ev, (a, b, (la, lb)) in blocks.items():
        share = 0.9
        if ev in prev:
            va, vb, (vla, vlb) = blocks[prev[ev]]
            val = evaluate_block(X, H, ds, start, va, vb, vla, vlb, seed, SHARES)
            if val:
                score = lambda s: (-val[s][0], val[s][1] if not np.isnan(val[s][1]) else 1e9, -s)
                share = min(SHARES, key=score)
        test = evaluate_block(X, H, ds, start, a, b, la, lb, seed, (share, 1.0))
        rows.append(dict(event=ev, seed=seed, chosen_share=share, detected=test[share][0], delay_min=test[share][1],
                         FA_per_day=test[share][2], cur_detected=test[1.0][0], cur_delay_min=test[1.0][1], cur_FA_per_day=test[1.0][2]))
        log(ev, seed, "share", share, rows[-1])
    append(rows, "exp32_split_selected.csv")
log("done")
