"""Strengthening study F (for the papers): fixing the late alarms of history on the real compressor.

Cause of the delay: at the start of a leak the last earlier readings were taken before the leak and still look
normal, while the model learned from leak windows in which current readings AND history look abnormal.

Fix tested here, "normal-history augmentation" (training data only): for every positive window in the FITTING
set, one extra copy is added in which all history columns (last_*) are replaced by the history of a randomly
chosen NORMAL fitting window of the same unit (or of any unit if the unit has none). The copy keeps its current
readings and its label. The model thereby also sees the onset situation "current abnormal, history normal".
Calibration and test windows are never augmented; thresholds come from the calibration normals as in exp16.

MetroPT-3: identical protocol to exp16 / exp24 (forward in time, F2-F4, five schedules, 1 and 5 false alarms/day).
AI4I-PMDI (5 seeds) and C-MAPSS FD001 (3 seeds): PR-AUC with grouped CV, to check that the fix does not hurt there.

Out: results/exp27_onset_metropt.csv, results/exp27_onset_cv.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score
from pfi.data import load_metropt, load_ai4i, load_cmapss
from pfi.schedules import random_mix, ai4i_realistic, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong
from pfi.evaluate import XGB
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 10)))
ONLY = os.environ.get("ONLY")


def augment(F, y, unit, fit, seed):
    """Return (F_aug, y_aug): fitting rows plus one normal-history copy of every positive fitting row."""
    r = np.random.default_rng(seed)
    hcols = [c for c in F.columns if c.startswith("last_")]
    Ff = F.iloc[fit]; yf = y[fit]; uf = unit[fit]
    pos = np.where(yf == 1)[0]; neg = np.where(yf == 0)[0]
    by_unit = pd.Series(neg).groupby(uf[neg]).apply(lambda s: s.to_numpy()).to_dict()
    donors = np.array([r.choice(by_unit[uf[i]]) if uf[i] in by_unit else r.choice(neg) for i in pos])
    copy = Ff.iloc[pos].copy()
    copy[hcols] = Ff.iloc[donors][hcols].to_numpy()
    return pd.concat([Ff, copy], ignore_index=True), np.concatenate([yf, np.ones(len(pos), int)])


def fit_predict(Ftr, ytr, Fte, seed):
    m = xgb.XGBClassifier(**PARAMS, random_state=seed); m.fit(Ftr, ytr)
    return m.predict_proba(Fte)[:, 1]


def features(rep, X, H, static, y, rows):
    if rep in ("current", "locf_ind"):
        return build_features(rep, X, H, static, rows)
    if rep.startswith("AMA"):
        return build_features("cur_last", X, H, static, rows)
    return build_strong("ev_gate", X, H, static, y, rows)


REPS = ["current", "AMA", "AMA+aug", "ev_gate", "ev_gate+aug"]

# ------------------------------------------------------------------ MetroPT-3, event by event
if not ONLY or ONLY == "metropt":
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
            for rep in REPS:
                Fm = features(rep, X, H, ds.static, ds.y, fit)
                if rep.endswith("+aug"):
                    Ftr, ytr = augment(Fm, ds.y, ds.unit, fit, seed)
                else:
                    Ftr, ytr = Fm.iloc[fit], ds.y[fit]
                p_all = fit_predict(Ftr, ytr, Fm.iloc[np.concatenate([cal, te])], seed)
                pc, pt = p_all[:len(cal)], p_all[len(cal):]
                for target in (1.0, 5.0):
                    rate = min(1.0, target * cal_days / len(cal))
                    thr = np.quantile(pc, 1 - rate, method="higher"); al = pt > thr
                    hit = np.where(al & leak)[0]
                    delay = ((st.iloc[hit[0]] + WIN - la).total_seconds() / 60) if len(hit) else np.nan
                    rows.append(dict(event=ev, seed=seed, method=rep, FA_target_per_day=target,
                                     PR_AUC=average_precision_score(yt, pt), detected=int(len(hit) > 0),
                                     delay_min=max(delay, 0) if len(hit) else np.nan, FA_per_day=(al & (yt == 0)).sum() / te_days))
                r = rows[-2]; log("MetroPT", ev, seed, rep, "PR-AUC", round(r["PR_AUC"], 3), "| det", r["detected"],
                                  "| delay", r["delay_min"], "| FA/day", round(r["FA_per_day"], 2))
            append(rows, "exp27_onset_metropt.csv")

# ------------------------------------------------------------------ AI4I-PMDI and C-MAPSS FD001: does the fix hurt?
if not ONLY or ONLY == "cv":
    rows = []
    for name, seeds in [("AI4I-PMDI", range(5)), ("C-MAPSS FD001", range(3))]:
        ds = load_ai4i() if name == "AI4I-PMDI" else load_cmapss("FD001")
        static = ds.static if name == "AI4I-PMDI" else pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
        for seed in seeds:
            sch = ai4i_realistic(ds, 100 + seed) if name == "AI4I-PMDI" else random_mix(ds, 100 + seed)
            X = apply_schedule(ds.X, sch, ds.groups); H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
            hidden = hidden_mask(ds, sch) if name == "AI4I-PMDI" else None
            for rep in REPS:
                p = np.full(len(ds.y), np.nan)
                for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(ds.y)), ds.y, ds.unit):
                    Fm = features(rep, X, H, static, ds.y, tr)
                    Ftr, ytr = augment(Fm, ds.y, ds.unit, tr, seed) if rep.endswith("+aug") else (Fm.iloc[tr], ds.y[tr])
                    p[te] = fit_predict(Ftr, ytr, Fm.iloc[te], seed)
                r = dict(dataset=name, seed=seed, method=rep, PR_AUC=average_precision_score(ds.y, p))
                if hidden is not None:
                    keep = hidden | (ds.y == 0); r["PR_AUC_hidden"] = average_precision_score(ds.y[keep], p[keep])
                rows.append(r); log(name, seed, rep, round(r["PR_AUC"], 4))
                append(rows, "exp27_onset_cv.csv")
log("done")
