"""Hybrid of the evidence-gated history (XGBoost) and the causal Transformer (for the papers).

Inside every outer training fold, 20% of the training units are held out as validation units. On the remaining
fitting units, (a) XGBoost with the evidence-gated history and (b) the causal Transformer (two configurations,
early stopping on the validation units) are trained. The hybrid score is w * p_XGB + (1 - w) * p_Transformer, with
w in {0, 0.25, 0.5, 0.75, 1} chosen on the validation units (best PR-AUC). No test unit is used for training,
stopping or choosing w. The two single models from the same run are reported as well, so the comparison is fair.

Out: results/exp36_hybrid_<dataset>.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import time
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import condition_normalise
from pfi.strong import build_strong
from pfi.evaluate import XGB
from pfi.grud import make_sequences
from pfi.transformer import fit_predict_transformer
from pfi.runner import append, log

NJ = int(os.environ.get("NJOBS", 10)); torch.set_num_threads(NJ)
ONLY = os.environ.get("ONLY"); NSEEDS = int(os.environ.get("NSEEDS", 3))
CFG = {"AI4I-PMDI": [dict(d_model=128, layers=2, lr=5e-4), dict(d_model=32, layers=1, lr=1e-3)],
       "C-MAPSS FD001": [dict(d_model=64, layers=2, lr=5e-4), dict(d_model=64, layers=2, lr=1e-3)],
       "C-MAPSS FD002": [dict(d_model=64, layers=2, lr=5e-4), dict(d_model=64, layers=2, lr=1e-3)]}
WS = [0.0, 0.25, 0.5, 0.75, 1.0]
for name in [n for n in CFG if not ONLY or ONLY in n]:
    rows = []
    ai4i = name == "AI4I-PMDI"; multi = name.endswith("FD002")
    ds = load_ai4i() if ai4i else load_cmapss(name.split()[-1])
    static = ds.static.astype(float) if ai4i else pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    cond = ds.static["cond"].to_numpy() if multi else None; y = ds.y; n = len(y)
    seeds = [int(x) for x in os.environ["SEEDS"].split(",")] if os.environ.get("SEEDS") else range(NSEEDS if not multi else 1)
    for seed in seeds:
        sch = ai4i_realistic(ds, 100 + seed) if ai4i else random_mix(ds, 100 + seed)
        X = apply_schedule(ds.X, sch, ds.groups); hidden = hidden_mask(ds, sch) if ai4i else None
        P = {k: np.full(n, np.nan) for k in ("gate", "transformer", "hybrid")}; ws = []; t0 = time.time()
        for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), y, ds.unit)):
            Xf = condition_normalise(X, cond, tr) if multi else X
            Hf = past_features(Xf, ds.unit, ds.order, stats=("last", "stale"))
            tr_u = np.unique(ds.unit[tr]); te_u = np.unique(ds.unit[te])
            a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed + f).split(tr_u, groups=tr_u))
            fit_u, val_u = tr_u[a], tr_u[b]
            fit = np.where(np.isin(ds.unit, fit_u))[0]; val = np.where(np.isin(ds.unit, val_u))[0]
            # (a) evidence-gated history with XGBoost, fitted on the fitting units only
            F = build_strong("ev_gate", Xf, Hf, static.reset_index(drop=True), y, fit)
            m = xgb.XGBClassifier(**dict(XGB, n_jobs=NJ), random_state=seed); m.fit(F.iloc[fit], y[fit])
            g_val, g_te = m.predict_proba(F.iloc[val])[:, 1], m.predict_proba(F.iloc[te])[:, 1]
            # (b) causal Transformer, best of two configurations on the validation units
            mu = np.nanmean(Xf.to_numpy(float)[tr], 0); sd = np.nanstd(Xf.to_numpy(float)[tr], 0); sd[sd == 0] = 1
            seqs = {}
            for k, us in [("fit", fit_u), ("val", val_u), ("te", te_u)]:
                s, idxs = make_sequences(Xf, static, ds.unit, ds.order, us, mu, sd)
                yy = np.zeros(s["valid"].shape)
                for bi, i in enumerate(idxs):
                    yy[bi, :len(i)] = y[i]
                seqs[k] = (s, torch.tensor(yy, dtype=torch.float32), idxs)
            best = None
            for cfg in CFG[name]:
                pt, _, sc, pv = fit_predict_transformer(seqs["fit"][0], seqs["fit"][1], seqs["val"][0], seqs["val"][1],
                                                        seqs["te"][0], seed, also=seqs["val"][0], **cfg)
                if best is None or sc > best[0] + 1e-4:
                    best = (sc, cfg, pt, pv)
            _, _, pt, pv = best
            t_val = np.full(n, np.nan); t_te = np.full(n, np.nan)
            for bi, i in enumerate(seqs["val"][2]):
                t_val[i] = pv[bi, :len(i)]
            for bi, i in enumerate(seqs["te"][2]):
                t_te[i] = pt[bi, :len(i)]
            t_val, t_te = t_val[val], t_te[te]
            # weight chosen on the validation units only
            w = max(WS, key=lambda w: (average_precision_score(y[val], w * g_val + (1 - w) * t_val), -abs(w - 0.5)))
            ws.append(w)
            P["gate"][te] = g_te; P["transformer"][te] = t_te; P["hybrid"][te] = w * g_te + (1 - w) * t_te
            log(name, seed, "fold", f, "w", w)
        for k, p in P.items():
            r = dict(dataset=name, seed=seed, model=k, PR_AUC=average_precision_score(y, p), weights=str(ws),
                     minutes=round((time.time() - t0) / 60, 1))
            if hidden is not None:
                keep = hidden | (y == 0); r["PR_AUC_hidden"] = average_precision_score(y[keep], p[keep])
            rows.append(r); log(name, seed, k, round(r["PR_AUC"], 4))
        append(rows, f"exp36_hybrid_{name.replace(' ', '_')}{os.environ.get('OUT_TAG', '')}.csv")
log("done")
