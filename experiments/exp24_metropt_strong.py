"""Strengthening studies C and D on the real compressor (MetroPT-3), event by event (for the papers).

Identical protocol to exp16 (thesis Table 4.16): forward in time, one test block per leak (F2, F3, F4), the most
recent 20% of normal training windows held out to set the threshold for 1 false alarm per day (and 5 per day),
five schedules (seeds 0 to 4). Only the inputs change.

Inputs: current readings; LOCF + indicators; AMA (current + last, no age); ama_delta; ev_gate; ev_gate_delta.
The evidence gate is estimated on the fitting windows only (never on the calibration or test windows).

Out: results/exp24_metropt_strong.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_metropt
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong
from pfi.evaluate import fit_predict
from pfi.runner import append, log

ds = load_metropt(); start = ds.meta["start"]; F = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ds.meta["failures"]]
mids = [F[k][1] + (F[k + 1][0] - F[k][1]) / 2 for k in range(3)]
blocks = {"F2": (mids[0], mids[1], F[1]), "F3": (mids[1], mids[2], F[2]), "F4": (mids[2], start.max() + pd.Timedelta("1h"), F[3])}
METHODS = ["current", "locf_ind", "AMA", "ama_delta", "ev_gate", "ev_gate_delta"]
TARGETS = [1.0, 5.0]
WIN = pd.Timedelta("10min")
SEEDS = [0, 1, 2, 3, 4]
rows = []
for seed in SEEDS:
    sch = random_mix(ds, 100 + seed); X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    for ev, (a, b, (la, lb)) in blocks.items():
        tr = np.where(start < a)[0]; te = np.where((start >= a) & (start < b))[0]
        trn = tr[ds.y[tr] == 0]; cut = start.iloc[trn].quantile(0.8)
        cal = trn[(start.iloc[trn] >= cut).to_numpy()]; fit = np.setdiff1d(tr, cal)
        cal_days = (start.iloc[cal].max() - start.iloc[cal].min() + WIN).total_seconds() / 86400
        te_days = (start.iloc[te].max() - start.iloc[te].min() + WIN).total_seconds() / 86400
        st = start.iloc[te].reset_index(drop=True); yt = ds.y[te]
        leak = ((st + WIN > la) & (st <= lb)).to_numpy() & (yt == 1)
        for m in METHODS:
            if m in ("current", "locf_ind"):
                Fm = build_features(m, X, H, ds.static, fit)
            elif m == "AMA":
                Fm = build_features("cur_last", X, H, ds.static, fit)
            else:
                Fm = build_strong(m, X, H, ds.static, ds.y, fit)
            p_all, _ = fit_predict(Fm.iloc[fit], ds.y[fit], Fm.iloc[np.concatenate([cal, te])], seed)
            pc, pt = p_all[:len(cal)], p_all[len(cal):]
            for target in TARGETS:
                rate = min(1.0, target * cal_days / len(cal))
                thr = np.quantile(pc, 1 - rate, method="higher"); al = pt > thr
                hit = np.where(al & leak)[0]
                delay = ((st.iloc[hit[0]] + WIN - la).total_seconds() / 60) if len(hit) else np.nan
                rows.append(dict(event=ev, seed=seed, method=m, FA_target_per_day=target,
                                 PR_AUC=average_precision_score(yt, pt), detected=int(len(hit) > 0),
                                 delay_min=max(delay, 0) if len(hit) else np.nan,
                                 FA_per_day=(al & (yt == 0)).sum() / te_days))
            r = rows[-2]
            log(ev, seed, m, "PR-AUC", round(r["PR_AUC"], 3), "| detected", r["detected"], "| delay", r["delay_min"],
                "| FA/day", round(r["FA_per_day"], 2))
        append(rows, "exp24_metropt_strong.csv")
log("done")
