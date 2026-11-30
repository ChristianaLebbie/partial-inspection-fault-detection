"""Strengthening study E (for the papers): GRU-D with hyperparameter search, on AI4I-PMDI.

The thesis ran GRU-D in one fixed configuration (64 hidden units, lr 0.005, batch 8). Here, inside every outer
training fold, six configurations are trained on the same fitting machines and the one with the best PR-AUC on the
held-out validation machines (20% of the training machines, never test machines) is used for the test machines.
The fixed thesis configuration is always one of the candidates. Schedules, seeds, folds and inputs are identical
to exp18.

Out: results/exp26_grud_tuned.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import time
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, apply_schedule, hidden_mask
from pfi.grud import make_sequences, fit_predict_grud
from pfi.runner import append, log

torch.set_num_threads(int(os.environ.get("NJOBS", 10)))
SEEDS = [0, 1, 2][:int(os.environ.get("NSEEDS", 3))]
GRID = [dict(hidden=64, lr=5e-3, batch=8),      # thesis configuration
        dict(hidden=32, lr=5e-3, batch=8), dict(hidden=128, lr=5e-3, batch=8),
        dict(hidden=64, lr=1e-3, batch=8), dict(hidden=64, lr=5e-3, batch=32), dict(hidden=128, lr=1e-3, batch=16)]
ds = load_ai4i(); static = ds.static.astype(float); y = ds.y; n = len(y)
rows = []
for seed in SEEDS:
    sch = ai4i_realistic(ds, 100 + seed); X = apply_schedule(ds.X, sch, ds.groups); hidden = hidden_mask(ds, sch)
    p = np.full(n, np.nan); t0 = time.time(); chosen = []
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(outer.split(np.zeros(n), y, ds.unit)):
        mu = np.nanmean(X.to_numpy(float)[tr], 0); sd = np.nanstd(X.to_numpy(float)[tr], 0); sd[sd == 0] = 1
        tr_units = np.unique(ds.unit[tr]); te_units = np.unique(ds.unit[te])
        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed + f).split(tr_units, groups=tr_units))
        seqs = {}
        for k, us in [("fit", tr_units[a]), ("val", tr_units[b]), ("te", te_units)]:
            s, idxs = make_sequences(X, static, ds.unit, ds.order, us, mu, sd)
            yy = np.zeros(s["valid"].shape)
            for bi, i in enumerate(idxs):
                yy[bi, :len(i)] = y[i]
            seqs[k] = (s, torch.tensor(yy, dtype=torch.float32), idxs)
        best = None
        for cfg in GRID:
            # validation predictions of this configuration (the 'test' argument is the validation set here)
            pv, _ = fit_predict_grud(seqs["fit"][0], seqs["fit"][1], seqs["val"][0], seqs["val"][1], seqs["val"][0], seed, **cfg)
            vmask = seqs["val"][0]["valid"].numpy(); score = average_precision_score(seqs["val"][1].numpy()[vmask], pv[vmask])
            if best is None or score > best[0] + 1e-4:
                best = (score, cfg)
        chosen.append(str(best[1]))
        pt, _ = fit_predict_grud(seqs["fit"][0], seqs["fit"][1], seqs["val"][0], seqs["val"][1], seqs["te"][0], seed, **best[1])
        for bi, i in enumerate(seqs["te"][2]):
            p[i] = pt[bi, :len(i)]
        log("seed", seed, "fold", f, "chosen", best[1], "val PR-AUC", round(best[0], 3))
    keep = hidden | (y == 0)
    r = dict(dataset="AI4I-PMDI", model="GRU-D tuned", seed=seed, minutes=round((time.time() - t0) / 60, 1),
             PR_AUC=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p),
             PR_AUC_hidden=average_precision_score(y[keep], p[keep]), chosen=" | ".join(chosen))
    rows.append(r); log("seed", seed, "tuned GRU-D PR-AUC", round(r["PR_AUC"], 3), "hidden", round(r["PR_AUC_hidden"], 3))
    append(rows, "exp26_grud_tuned.csv")
log("done")
