"""Modern sequence baseline (for the papers): a causal Transformer, tuned, on AI4I-PMDI and C-MAPSS FD001 / FD002.

Same schedules, seeds and outer folds as exp18 (GRU-D) and exp13 (AMA). Inside every outer training fold, 20% of
the training machines are held out; four Transformer configurations are trained with early stopping on these
machines and the configuration with the best validation PR-AUC gives the test predictions (no test machine is used
for training, stopping or selection). FD002 readings are normalised within operating condition (training units).

Out: results/exp34_transformer_<dataset>.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask
from pfi.methods import condition_normalise
from pfi.grud import make_sequences
from pfi.transformer import fit_predict_transformer
from pfi.runner import append, log

torch.set_num_threads(int(os.environ.get("NJOBS", 10)))
ONLY = os.environ.get("ONLY"); SEEDS = [0, 1, 2][:int(os.environ.get("NSEEDS", 3))]
GRID = [dict(d_model=32, layers=1, lr=1e-3), dict(d_model=64, layers=2, lr=1e-3),
        dict(d_model=64, layers=2, lr=5e-4), dict(d_model=128, layers=2, lr=5e-4)]
for name in [n for n in ["AI4I-PMDI", "C-MAPSS FD001", "C-MAPSS FD002"] if not ONLY or ONLY in n]:
    rows = []
    if name == "AI4I-PMDI":
        ds = load_ai4i(); static = ds.static.astype(float)
    else:
        ds = load_cmapss(name.split()[-1]); static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    multi = name == "C-MAPSS FD002"; cond = ds.static["cond"].to_numpy() if multi else None; y = ds.y; n = len(y)
    for seed in SEEDS:
        sch = ai4i_realistic(ds, 100 + seed) if name == "AI4I-PMDI" else random_mix(ds, 100 + seed)
        X = apply_schedule(ds.X, sch, ds.groups); hidden = hidden_mask(ds, sch) if name == "AI4I-PMDI" else None
        p = np.full(n, np.nan); t0 = time.time(); chosen = []
        for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), y, ds.unit)):
            Xf = condition_normalise(X, cond, tr) if multi else X
            mu = np.nanmean(Xf.to_numpy(float)[tr], 0); sd = np.nanstd(Xf.to_numpy(float)[tr], 0); sd[sd == 0] = 1
            tr_u = np.unique(ds.unit[tr]); te_u = np.unique(ds.unit[te])
            a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed + f).split(tr_u, groups=tr_u))
            seqs = {}
            for k, us in [("fit", tr_u[a]), ("val", tr_u[b]), ("te", te_u)]:
                s, idxs = make_sequences(Xf, static, ds.unit, ds.order, us, mu, sd)
                yy = np.zeros(s["valid"].shape)
                for bi, i in enumerate(idxs):
                    yy[bi, :len(i)] = y[i]
                seqs[k] = (s, torch.tensor(yy, dtype=torch.float32), idxs)
            best = None
            for cfg in GRID:
                pt, ep, vscore = fit_predict_transformer(seqs["fit"][0], seqs["fit"][1], seqs["val"][0], seqs["val"][1],
                                                         seqs["te"][0], seed, **cfg)
                if best is None or vscore > best[0] + 1e-4:
                    best = (vscore, cfg, pt)
            chosen.append(str(best[1]))
            for bi, i in enumerate(seqs["te"][2]):
                p[i] = best[2][bi, :len(i)]
            log(name, seed, "fold", f, "chosen", best[1], "val", round(best[0], 3))
        r = dict(dataset=name, model="causal Transformer (tuned)", seed=seed, minutes=round((time.time() - t0) / 60, 1),
                 PR_AUC=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p), chosen=" | ".join(chosen))
        if hidden is not None:
            keep = hidden | (y == 0); r["PR_AUC_hidden"] = average_precision_score(y[keep], p[keep])
        rows.append(r); log(name, seed, "Transformer PR-AUC", round(r["PR_AUC"], 4), "hidden", round(r.get("PR_AUC_hidden", np.nan), 4))
        append(rows, f"exp34_transformer_{name.replace(' ', '_')}.csv")
log("done")
