"""Chapter 1 (extra): is the AMA gain still there when every model is tuned?

Same datasets, schedules, seeds and outer folds as exp13 (5-fold grouped CV by machine; AI4I realistic schedule;
C-MAPSS random schedule; FD002 readings normalised within operating condition with training statistics).
The fixed settings of exp13 may favour one feature set, so here the hyperparameters of XGBoost and of histogram
gradient boosting are tuned separately for the current-readings input and for the AMA input, with the same budget.

Tuning inside each outer training fold only: 20% of the training machines are held out as validation machines,
N_CONFIGS random configurations are tried, the best by validation PR-AUC is refitted on all training records.
No test machine is used for tuning. Test probabilities are saved for later paired bootstrap tests.

Run:  python experiments/exp19_tuned_models.py
Env:  NSEEDS (default 3), ONLY (e.g. "AI4I"), N_CONFIGS (default 12), MODELS (default "xgb_tuned,hgb_tuned")
Out:  results/exp19_tuned_models_safe.csv, results/predictions/exp19_safe_*.npz
      SAFE=1 (default): the fixed settings of exp13 are always a candidate and a tuned setting must beat them by
      MARGIN=0.01 on the validation machines, so tuning cannot make a baseline worse than the fixed settings.
      SAFE=0 reproduces the first version.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import build_features, condition_normalise
from pfi.runner import append, log, PRED

SEEDS = [0, 1, 2][:int(os.environ.get("NSEEDS", 3))]
ONLY = os.environ.get("ONLY")
N_CONFIGS = int(os.environ.get("N_CONFIGS", 12))
MODELS = os.environ.get("MODELS", "xgb_tuned,hgb_tuned").split(",")


def sample_config(model, rng, pos_rate):
    if model == "xgb_tuned":
        spw = [1.0, float(np.sqrt((1 - pos_rate) / pos_rate)), float((1 - pos_rate) / pos_rate)]
        return dict(n_estimators=int(rng.choice([200, 400, 600])), max_depth=int(rng.integers(3, 9)),
                    learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
                    subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.5, 1.0)),
                    min_child_weight=float(rng.integers(1, 11)), reg_lambda=float(np.exp(rng.uniform(0, np.log(10)))),
                    scale_pos_weight=float(rng.choice(spw)))
    return dict(max_iter=int(rng.choice([200, 400, 600])), max_depth=int(rng.integers(3, 9)),
                learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
                min_samples_leaf=int(rng.choice([10, 20, 40, 80])), l2_regularization=float(np.exp(rng.uniform(-4, 2))),
                max_leaf_nodes=int(rng.choice([15, 31, 63])))


DEFAULT = {"xgb_tuned": dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=1.0,
                             min_child_weight=1.0, reg_lambda=1.0, scale_pos_weight=1.0),
           "hgb_tuned": dict(max_iter=300, max_depth=4, learning_rate=0.05, min_samples_leaf=20, l2_regularization=0.0,
                             max_leaf_nodes=31)}
MARGIN = float(os.environ.get("MARGIN", 0.01))   # a tuned configuration must beat the fixed one by this much on validation
SAFE = bool(int(os.environ.get("SAFE", 1)))      # SAFE=1: the fixed settings of exp13 are always a candidate
SUFFIX = "_safe" if SAFE else ""
# CURNORM=1 (correction, Dec 2026): on FD002 also normalize the current-readings baseline within operating condition,
# exactly as AMA, and run only that baseline, so the comparison isolates the effect of history.
CURNORM = bool(int(os.environ.get("CURNORM", 0)))
if CURNORM:
    SUFFIX += "_curnorm"


def make(model, cfg, seed):
    if model == "xgb_tuned":
        return xgb.XGBClassifier(**cfg, eval_metric="logloss", verbosity=0, n_jobs=2, tree_method="hist", random_state=seed)
    return HistGradientBoostingClassifier(**cfg, random_state=seed)


def fit_tuned(model, F, y, unit, tr, te, seed):
    """Tune on validation machines inside tr, refit on all of tr, predict te. Returns (p_te, best_cfg, best_val)."""
    rng = np.random.default_rng(seed * 1000 + 7)
    tr_units = np.unique(unit[tr])
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tr_units, groups=tr_units))
    fit_idx = tr[np.isin(unit[tr], tr_units[a])]; val_idx = tr[np.isin(unit[tr], tr_units[b])]
    pos = y[tr].mean(); best = (-1.0, None); base = None
    if SAFE and y[val_idx].sum() > 0:
        m = make(model, DEFAULT[model], seed); m.fit(F.iloc[fit_idx], y[fit_idx])
        base = average_precision_score(y[val_idx], m.predict_proba(F.iloc[val_idx])[:, 1])
    for _ in range(N_CONFIGS):
        cfg = sample_config(model, rng, pos)
        m = make(model, cfg, seed); m.fit(F.iloc[fit_idx], y[fit_idx])
        if y[val_idx].sum() == 0:
            continue
        s = average_precision_score(y[val_idx], m.predict_proba(F.iloc[val_idx])[:, 1])
        if s > best[0]:
            best = (s, cfg)
    if base is not None and best[0] < base + MARGIN:      # not clearly better than the fixed settings: keep them
        best = (base, DEFAULT[model])
    cfg = best[1] if best[1] is not None else sample_config(model, rng, pos)
    m = make(model, cfg, seed); m.fit(F.iloc[tr], y[tr])
    return m.predict_proba(F.iloc[te])[:, 1], cfg, best[0]


rows = []
for name in [n for n in ["AI4I-PMDI", "C-MAPSS FD001", "C-MAPSS FD002"] if not ONLY or ONLY in n]:
    if name == "AI4I-PMDI":
        ds = load_ai4i(); static = ds.static
    else:
        ds = load_cmapss(name.split()[-1])
        static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    multi = name == "C-MAPSS FD002"
    tagname = name.replace("C-MAPSS ", "cm_").replace("AI4I-PMDI", "ai4i")
    for seed in SEEDS:
        sch = ai4i_realistic(ds, 100 + seed) if name == "AI4I-PMDI" else random_mix(ds, 100 + seed)
        X = apply_schedule(ds.X, sch, ds.groups)
        H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
        hidden = hidden_mask(ds, sch) if name == "AI4I-PMDI" else None
        cache = {}

        def ama(tr):
            if not multi:
                return build_features("ama", X, H, static, tr)
            key = (len(tr), int(tr[0]), int(tr[-1]))
            if key not in cache:
                Z = condition_normalise(X, ds.static["cond"].to_numpy(), tr)
                cache.clear(); cache[key] = (Z, past_features(Z, ds.unit, ds.order, stats=("last", "stale")))
            Z, Hz = cache[key]
            return build_features("ama", Z, Hz, static, tr)

        builds = {"current": lambda tr: build_features("current", X, H, static, tr), "AMA": ama}
        if CURNORM and multi:
            builds = {"current_normalized": lambda tr: build_features(
                "current", condition_normalise(X, ds.static["cond"].to_numpy(), tr), H, static, tr)}
        n = len(ds.y)
        for model in MODELS:
            for feats, build in builds.items():
                t0 = time.time(); p = np.full(n, np.nan); fold = np.full(n, -1); cfgs = []
                for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), ds.y, ds.unit)):
                    F = build(tr)
                    p[te], cfg, v = fit_tuned(model, F, ds.y, ds.unit, tr, te, seed + f)
                    fold[te] = f; cfgs.append(dict(cfg=cfg, val_pr=round(v, 4)))
                np.savez_compressed(PRED / f"exp19{SUFFIX}_{tagname}_{model}_{feats}_s{seed}.npz", p=p, fold=fold)
                r = dict(dataset=name, model=model, features=feats, seed=seed, seconds=time.time() - t0,
                         PR_AUC=average_precision_score(ds.y, p), ROC_AUC=roc_auc_score(ds.y, p), configs=json.dumps(cfgs))
                if hidden is not None:
                    keep = hidden | (ds.y == 0); r["PR_AUC_hidden"] = average_precision_score(ds.y[keep], p[keep])
                rows.append(r); log(name, seed, model, feats, "PR-AUC", round(r["PR_AUC"], 3),
                                    "| hidden", round(r.get("PR_AUC_hidden", np.nan), 3), "| min", round(r["seconds"] / 60, 1))
                append(rows, f"exp19_tuned_models{SUFFIX}.csv")
log("done")
