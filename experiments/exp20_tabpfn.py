"""Chapter 1 (extra): a tabular foundation model (TabPFN) on current readings and on AMA features.

Same datasets, schedules, seeds and outer folds as exp13. TabPFN is a pretrained transformer that classifies by
in-context learning; it takes the feature table as it is (missing values stay missing). It is used here as
a strong, untuned reference model, in the spirit of tabular benchmarks such as TabArena. No test machine is used
for fitting. Long training sets are subsampled (all faults kept, normal records sampled) to keep CPU time
manageable; this is stated in the output (train_rows).

Setup (once, in the VS Code terminal, with the project environment active):
    pip install tabpfn
The weights are read from the local file given by TABPFN_WEIGHTS (default: your Papers Review folder).

Run:  python experiments/exp20_tabpfn.py
Env:  NSEEDS (default 3), ONLY (e.g. "AI4I"), MAXTRAIN (default 8000), TABPFN_WEIGHTS, N_ESTIMATORS (default 4)
Out:  results/exp20_tabpfn.csv, results/predictions/exp20_*.npz
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import build_features, condition_normalise
from pfi.runner import append, log, PRED, ROOT

try:
    from tabpfn import TabPFNClassifier
except ImportError:
    sys.exit("TabPFN is not installed. In the terminal run:  pip install tabpfn   then run this script again.")

SEEDS = [0, 1, 2][:int(os.environ.get("NSEEDS", 3))]
ONLY = os.environ.get("ONLY")
MAXTRAIN = int(os.environ.get("MAXTRAIN", 8000))
N_EST = int(os.environ.get("N_ESTIMATORS", 4))
CHUNK = int(os.environ.get("CHUNK", 2000))       # test rows per predict call; smaller uses less memory, same predictions
RESUME = os.environ.get("RESUME")               # path of an earlier results CSV: its (dataset, features, seed) rows are kept
                                                # and not recomputed (their prediction files must exist)
AMA_METHOD = os.environ.get("AMA_METHOD", "ama")  # "cur_last" = AMA as defined in the thesis (no age); "ama" = AMA + age
WEIGHTS = os.environ.get("TABPFN_WEIGHTS", str(ROOT.parent / "Papers Review" / "tabpfn-v3.5-20260909.safetensors"))


def make_clf(seed):
    kw = dict(model_path=WEIGHTS, device="cpu", n_estimators=N_EST, random_state=seed)
    try:
        return TabPFNClassifier(ignore_pretraining_limits=True, **kw)
    except TypeError:
        return TabPFNClassifier(**kw)


def subsample(y, tr, seed):
    """Keep every fault record of the training fold; sample normal records so that at most MAXTRAIN rows remain."""
    if len(tr) <= MAXTRAIN:
        return tr
    rng = np.random.default_rng(seed)
    pos = tr[y[tr] == 1]; neg = tr[y[tr] == 0]
    keep = rng.choice(neg, max(MAXTRAIN - len(pos), 1), replace=False)
    return np.sort(np.concatenate([pos, keep]))


rows, done = [], set()
if RESUME:
    for r in pd.read_csv(RESUME).to_dict("records"):
        tag = r["dataset"].replace("C-MAPSS ", "cm_").replace("AI4I-PMDI", "ai4i")
        if (PRED / f"exp20_{tag}_tabpfn_{r['features']}_s{int(r['seed'])}.npz").exists():
            rows.append(r); done.add((r["dataset"], r["features"], int(r["seed"])))
    log("resuming; kept", sorted(done))
for name in [n for n in ["AI4I-PMDI", "C-MAPSS FD001"] if not ONLY or ONLY in n]:   # FD002 is too large for CPU TabPFN
    if name == "AI4I-PMDI":
        ds = load_ai4i(); static = ds.static
    else:
        ds = load_cmapss(name.split()[-1])
        static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    tagname = name.replace("C-MAPSS ", "cm_").replace("AI4I-PMDI", "ai4i")
    for seed in SEEDS:
        sch = ai4i_realistic(ds, 100 + seed) if name == "AI4I-PMDI" else random_mix(ds, 100 + seed)
        X = apply_schedule(ds.X, sch, ds.groups)
        H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
        hidden = hidden_mask(ds, sch) if name == "AI4I-PMDI" else None
        n = len(ds.y)
        for feats in ["current", "AMA"]:
            if (name, feats, seed) in done:
                continue
            t0 = time.time(); p = np.full(n, np.nan); fold = np.full(n, -1); ntr = []
            for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), ds.y, ds.unit)):
                F = build_features("current" if feats == "current" else AMA_METHOD, X, H, static, tr).astype(float)
                use = subsample(ds.y, tr, seed + f); ntr.append(len(use))
                clf = make_clf(seed + f); clf.fit(F.iloc[use].to_numpy(), ds.y[use])
                out = np.concatenate([clf.predict_proba(F.iloc[te[i:i + CHUNK]].to_numpy())[:, 1] for i in range(0, len(te), CHUNK)])
                p[te] = out; fold[te] = f
            np.savez_compressed(PRED / f"exp20_{tagname}_tabpfn_{feats}_s{seed}.npz", p=p, fold=fold)
            r = dict(dataset=name, model="tabpfn", features=feats, seed=seed, seconds=time.time() - t0, train_rows=int(np.mean(ntr)),
                     PR_AUC=average_precision_score(ds.y, p), ROC_AUC=roc_auc_score(ds.y, p))
            if hidden is not None:
                keep = hidden | (ds.y == 0); r["PR_AUC_hidden"] = average_precision_score(ds.y[keep], p[keep])
            rows.append(r); log(name, seed, "TabPFN", feats, "PR-AUC", round(r["PR_AUC"], 3),
                                "| hidden", round(r.get("PR_AUC_hidden", np.nan), 3), "| min", round(r["seconds"] / 60, 1))
            append(rows, "exp20_tabpfn.csv")
log("done")
