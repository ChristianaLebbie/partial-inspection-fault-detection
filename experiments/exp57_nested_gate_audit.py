"""Post-hoc leakage audit of exp52.

Recomputes the outer-fold evaluation with inner-fold preprocessing fitted only
on each inner training split. In particular, the evidence gate is re-estimated
inside each inner split. The frozen exp52 primary results remain untouched.

Run one dataset at a time with DATA=ai4i|fd001|fd002|fd003|fd004|scania.
Outputs use exp57_* names and must be reported as a separately labelled audit.
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from pfi.data import load_ai4i, load_cmapss
from pfi.data_scania import load_scania
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import condition_normalise, _cols
from pfi.strong import kept_sensors
from pfi.evaluate import fit_predict, XGB
from pfi.runner import append, log, PRED, RES

# Keep all dataset loading, schedule creation, model definitions and constants
# identical to exp52. This audit deliberately changes only inner-fold fitting.
source = Path(__file__).with_name("exp52_confirmatory_router.py").read_text(encoding="utf-8")
start = source.index("        X = condition_normalise(X0, ds.static[\"cond\"].to_numpy(), tr) if MULTI else X0")
end = source.index("        CV = {}", start)
replacement = '''        # Outer-fit features are used only for outer-training -> outer-test fits.
        X_outer = condition_normalise(X0, ds.static["cond"].to_numpy(), tr) if MULTI else X0
        H_outer = past_features(X_outer, unit, ds.order, stats=("last", "stale"))
        FC_outer = pd.concat([X_outer, static], axis=1)
        keep_outer = kept_sensors(X_outer, H_outer, y, tr)
        FH_outer = pd.concat([X_outer, _cols(H_outer, "last", keep_outer), static], axis=1)
        pv, pt = {}, {}
        pt["C"] = fit_predict(FC_outer.iloc[tr], y[tr], FC_outer.iloc[te], seed, PARAMS)[0]
        pt["H"] = fit_predict(FH_outer.iloc[tr], y[tr], FH_outer.iloc[te], seed, PARAMS)[0]
        pv["C"] = np.full(len(tr), np.nan)
        pv["H"] = np.full(len(tr), np.nan)
        pv["S"] = np.full(len(tr), np.nan)
        for a, b in inner:
            # Refit condition normalisation and evidence selection without b.
            Xi = condition_normalise(X0, ds.static["cond"].to_numpy(), tr[a]) if MULTI else X0
            Hi = past_features(Xi, unit, ds.order, stats=("last", "stale"))
            FCi = pd.concat([Xi, static], axis=1)
            keep_i = kept_sensors(Xi, Hi, y, tr[a])
            FHi = pd.concat([Xi, _cols(Hi, "last", keep_i), static], axis=1)
            pv["C"][b] = fit_predict(FCi.iloc[tr[a]], y[tr[a]], FCi.iloc[tr[b]], seed, PARAMS)[0]
            pv["H"][b] = fit_predict(FHi.iloc[tr[a]], y[tr[a]], FHi.iloc[tr[b]], seed, PARAMS)[0]
            pv["S"][b] = seq_fit_predict(cfgs[k], Xi, tr[a], tr[b], seed)
        pt["S"] = seq_fit_predict(cfgs[k], X_outer, tr, te, seed)

'''
source = source[:start] + replacement + source[end:]
source = source.replace(
    'PRED / f"exp52_{DATA}_{m}_s{seed}.npz"',
    'PRED / f"exp57_{DATA}_{m}_s{seed}.npz"',
)
source = source.replace('f"exp52_{DATA}{os.environ.get(\'TAG\', \'\')}.csv"',
                        'f"exp57_{DATA}{os.environ.get(\'TAG\', \'\')}.csv"')
assert 'exp52_{DATA}_{m}_s{seed}.npz' not in source
assert 'exp57_{DATA}_{m}_s{seed}.npz' in source
assert 'exp52_{DATA}{os.environ.get' not in source
assert 'exp57_{DATA}{os.environ.get' in source
exec(compile(source, str(Path(__file__)), "exec"), globals())
