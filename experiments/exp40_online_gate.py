"""Online (re-estimated) evidence gate versus the static gate, under a change of inspection schedule.

Question: the thesis gate is static (kept sensors fixed from training records). Would re-estimating the kept
sensors from data gathered in deployment help when deployment differs from training?

Setting (AI4I-PMDI, as exp4): models are trained on the training machines under schedule A and used on the test
machines under schedule B (5 schedules -> 25 train/test pairs, incl. A = B as control), 3 seeds, 5-fold CV over
machines. Each test machine's records are split in time: the EARLY half is the "already seen" deployment period,
whose fault labels are assumed known (confirmed with a delay); the LATE half is where every input is scored.

Inputs (XGBoost, same settings):
  AMA          current readings + last reading of every sensor
  static_gate  evidence gate estimated on training records (schedule A) only -- the thesis rule
  online_gate  evidence gate re-estimated on the EARLY deployment records (schedule B) only
  pooled_gate  evidence gate estimated on training records + EARLY deployment records
The model is always trained on the training machines only (schedule A features, chosen sensor set); LATE records
are never used for any choice. All inputs are scored on the same LATE records.

Out: results/exp40_online_gate.csv (per pair, seed, input), results/exp40_online_gate_kept.csv (kept sets),
     results/exp40_online_gate_bootstrap.csv (pooled paired bootstrap over machines, LATE records)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i
from pfi.schedules import random_mix, round_robin, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import _cols
from pfi.strong import kept_sensors
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log

NJ = int(os.environ.get("NJOBS", "2")); PARAMS = dict(XGB, n_jobs=NJ)
POL = {"uniform": None, "A-heavy": [0.6, 0.2, 0.2], "C-heavy": [0.2, 0.2, 0.6], "rare-C": [0.45, 0.45, 0.10],
       "round-robin": "rr"}
SEEDS = [0, 1, 2]
INPUTS = ["AMA", "static_gate", "online_gate", "pooled_gate"]

ds = load_ai4i(); y = ds.y; n = len(y)
# early / late halves of each machine's records, in time order
late = np.zeros(n, bool)
for u in np.unique(ds.unit):
    idx = np.where(ds.unit == u)[0]; idx = idx[np.lexsort((idx, ds.order[idx]))]
    late[idx[len(idx) // 2:]] = True
early = ~late

rows, kept_rows, preds = [], [], {}
for seed in SEEDS:
    feats = {}
    for k, pol in enumerate(POL):
        sch = round_robin(ds, 300 + seed) if POL[pol] == "rr" else random_mix(ds, 300 + 10 * k + seed, POL[pol])
        X = apply_schedule(ds.X, sch, ds.groups)
        feats[pol] = (X, past_features(X, ds.unit, ds.order, stats=("last", "stale")), hidden_mask(ds, sch))
    for trp in POL:
        for tep in POL:
            Xa, Ha, _ = feats[trp]; Xb, Hb, hidb = feats[tep]
            sensors = list(Xa.columns)
            for inp in INPUTS:
                def build(tr, inp=inp):
                    te = np.setdiff1d(np.arange(n), tr)
                    te_early = te[early[te]]
                    if inp == "AMA":
                        keep = sensors
                    elif inp == "static_gate":
                        keep = kept_sensors(Xa, Ha, y, tr)
                    elif inp == "online_gate":
                        keep = kept_sensors(Xb, Hb, y, te_early)
                    else:  # pooled: training rows under A + early deployment rows under B
                        Xc = Xb.copy(); Hc = Hb.copy()
                        Xc.iloc[tr] = Xa.iloc[tr].to_numpy(); Hc.iloc[tr] = Ha.iloc[tr].to_numpy()
                        keep = kept_sensors(Xc, Hc, y, np.concatenate([tr, te_early]))
                    kept_rows.append(dict(seed=seed, train_policy=trp, test_policy=tep, input=inp,
                                          kept=";".join(keep)))
                    Fa = pd.concat([Xa, _cols(Ha, "last", keep), ds.static], axis=1)
                    Fb = pd.concat([Xb, _cols(Hb, "last", keep), ds.static], axis=1)
                    F = Fb.copy(); F.iloc[tr] = Fa.iloc[tr].to_numpy(); return F
                p = cv_predict(ds, build, seed, inner=False, params=PARAMS)["p"]
                preds[(trp, tep, seed, inp)] = p.astype(np.float32)
                m_h = late & (hidb | (y == 0))
                rows.append(dict(seed=seed, train_policy=trp, test_policy=tep, input=inp,
                                 PR_AUC_late=average_precision_score(y[late], p[late]),
                                 PR_AUC_late_hidden=average_precision_score(y[m_h], p[m_h])))
            log(seed, trp, "->", tep, [round(r["PR_AUC_late"], 3) for r in rows[-len(INPUTS):]])
        append(rows, "exp40_online_gate.csv"); append(kept_rows, "exp40_online_gate_kept.csv")

# pooled paired bootstrap over machines on LATE records, over all pairs and seeds
yl, ul = y[late], ds.unit[late]
keys = sorted({k[:3] for k in preds})
boot = []
for subset, sel in [("all pairs", keys), ("schedule changed", [k for k in keys if k[0] != k[1]]),
                    ("same schedule", [k for k in keys if k[0] == k[1]])]:
    for a, b in [("static_gate", "online_gate"), ("static_gate", "pooled_gate"), ("AMA", "online_gate"),
                 ("AMA", "static_gate")]:
        d = bootstrap_diff(yl, ul, [preds[k + (a,)][late] for k in sel], [preds[k + (b,)][late] for k in sel],
                           B=1000, seed=1)
        boot.append(dict(subset=subset, comparison=f"{b} - {a}", n_runs=len(sel), **d))
        log(subset, b, "-", a, {k: round(v, 4) for k, v in d.items()})
append(boot, "exp40_online_gate_bootstrap.csv")
log("done")
