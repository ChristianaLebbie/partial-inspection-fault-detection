"""Baselines for the exp52 confirmatory datasets FD003/FD004 (never used before): AMA (current + last, no age) and
LOCF + indicators, XGBoost, same schedules (random_mix 100+seed), same 5 outer folds grouped by engine as exp52,
FD004 normalised within operating condition with training engines only. The evidence gate is exp52's expert H.
Out: results/predictions/exp52b_<data>_<input>_s<seed>.npz"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from pfi.data import load_cmapss
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features, condition_normalise
from pfi.evaluate import cv_predict, XGB
from pfi.runner import PRED, log
for d in ["fd003", "fd004"]:
    ds = load_cmapss(d.upper()); static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    for seed in [0, 1, 2]:
        X0 = apply_schedule(ds.X, np.asarray(random_mix(ds, 100 + seed)), ds.groups)
        def build(inp):
            def f(tr):
                X = condition_normalise(X0, ds.static["cond"].to_numpy(), tr) if d == "fd004" else X0
                H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
                return build_features(inp, X, H, static, tr)
            return f
        for name, inp in (("AMA", "cur_last"), ("locf_ind", "locf_ind")):
            res = cv_predict(ds, build(inp), seed, inner=False, params=dict(XGB, n_jobs=2))
            np.savez_compressed(PRED / f"exp52b_{d}_{name}_s{seed}.npz", p=res["p"]); log(d, seed, name, "saved")
log("done")
