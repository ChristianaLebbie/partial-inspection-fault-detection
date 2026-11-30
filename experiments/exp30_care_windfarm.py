"""Step B (for the papers): a second real dataset with many failures, CARE wind farm A (5 turbines, 22 recordings,
9 fault events with records in normal operation). See src/pfi/data_care.py for the preparation.

Protocol, as for the other datasets:
  * schedule: every hourly record reports one of three sensor groups (T temperatures, E electrical, M mechanical),
    drawn at random (random_mix, seed 100+s), seeds 0-2;
  * leave-one-TURBINE-out cross-validation (5 folds grouped by turbine); inner grouped CV on the training turbines
    gives out-of-fold scores used ONLY to set alarm thresholds (no test turbine is ever used);
  * inputs: current readings; LOCF + indicators; AMA (current + last reading); evidence gate (tau 0.5);
    complete data (reference); and the split alarm rule (90% of the false-alarm budget to the current model, 10% to
    the AMA model), fixed in advance;
  * measures: PR-AUC; recall and false alarms at 1 false alarm per 100 normal records; per fault event: detected
    and delay (hours from the start of the labelled window to the first alarm inside it);
  * paired bootstrap over recordings (22 units), pooled over seeds.

Out: results/exp30_care.csv, results/exp30_care_events.csv, results/exp30_care_bootstrap.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from pfi.data_care import load_care
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong, kept_sensors
from pfi.evaluate import XGB, bootstrap_diff
from pfi.runner import append, log

PARAMS = dict(XGB, n_jobs=int(os.environ.get("NJOBS", 10))); FA = 1.0; SHARE = 0.9
ds = load_care("A"); asset = ds.meta["asset"]; y = ds.y; n = len(y)
log(f"CARE A: {n} records, {y.sum()} positive, {len(np.unique(ds.unit))} recordings, {len(np.unique(asset))} turbines")


def fitp(Ftr, ytr, Fte, seed):
    m = xgb.XGBClassifier(**PARAMS, random_state=seed); m.fit(Ftr, ytr)
    return m.predict_proba(Fte)[:, 1]


def run_cv(build, seed):
    """Leave-one-turbine-out predictions and, per outer fold, inner out-of-fold scores of the training turbines."""
    p = np.full(n, np.nan); inner = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), y, asset):
        F = build(tr); p[te] = fitp(F.iloc[tr], y[tr], F.iloc[te], seed)
        ip = np.full(len(tr), np.nan)
        for a, b in StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(tr, y[tr], asset[tr]):
            ip[b] = fitp(F.iloc[tr[a]], y[tr[a]], F.iloc[tr[b]], seed)
        inner.append((tr, ip, te))
    return p, inner


def alarms_single(p, inner, rate=FA / 100):
    al = np.zeros(n, bool)
    for tr, ip, te in inner:
        t = np.quantile(ip[y[tr] == 0], 1 - rate); al[te] = p[te] > t
    return al


def alarms_split(pc, ic, ph, ih, share=SHARE, rate=FA / 100):
    """Union of a current-model alarm and a history-model alarm; budget split share : 1-share on the inner normals,
    scaled down together until the union of inner alarms meets the target rate."""
    al = np.zeros(n, bool)
    for (tr, ipc, te), (_, iph, _) in zip(ic, ih):
        norm = y[tr] == 0; allowed = rate * norm.sum()
        for s in np.linspace(1, 0, 201):
            tc = np.quantile(ipc[norm], 1 - min(1, rate * share * s)) if s > 0 else np.inf
            th = np.quantile(iph[norm], 1 - min(1, rate * (1 - share) * s)) if s > 0 and share < 1 else np.inf
            if ((ipc[norm] > tc) | (iph[norm] > th)).sum() <= allowed:
                break
        al[te] = (pc[te] > tc) | (ph[te] > th)
    return al


def event_rows(al, method, seed):
    out = []
    for rec in np.unique(ds.unit[y == 1]):
        m = (ds.unit == rec) & (y == 1); idx = np.where(m)[0]
        hit = idx[al[idx]]; t0 = ds.meta["time"].iloc[idx].min()
        out.append(dict(seed=seed, method=method, recording=int(rec), turbine=int(asset[idx[0]]),
                        fault=ds.meta["event_desc"][idx[0]], detected=int(len(hit) > 0),
                        delay_h=(ds.meta["time"].iloc[hit].min() - t0).total_seconds() / 3600 if len(hit) else np.nan,
                        flagged=al[idx].mean()))
    return out


rows, evrows, preds = [], [], {}
for seed in (0, 1, 2):
    X = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    log("seed", seed, "evidence gate keeps", len(kept_sensors(X, H, y, np.arange(n))), "of", X.shape[1], "sensors")
    builds = {"current": lambda tr: build_features("current", X, H, ds.static, tr),
              "locf_ind": lambda tr: build_features("locf_ind", X, H, ds.static, tr),
              "AMA": lambda tr: build_features("cur_last", X, H, ds.static, tr),
              "ev_gate": lambda tr: build_strong("ev_gate", X, H, ds.static, y, tr),
              "complete": lambda tr: build_features("current", ds.X, H, ds.static, tr)}
    res = {}
    for name, b in builds.items():
        p, inner = run_cv(b, seed); res[name] = (p, inner); preds[(name, seed)] = p
        al = alarms_single(p, inner)
        rows.append(dict(seed=seed, method=name, PR_AUC=average_precision_score(y, p), ROC_AUC=roc_auc_score(y, p),
                         recall=al[y == 1].mean(), FA_per100=100 * (al & (y == 0)).sum() / (y == 0).sum()))
        evrows += event_rows(al, name, seed)
        log("seed", seed, name, {k: round(v, 4) for k, v in rows[-1].items() if isinstance(v, float)})
    al = alarms_split(res["current"][0], res["current"][1], res["AMA"][0], res["AMA"][1])
    rows.append(dict(seed=seed, method="split 90/10 (current + AMA)", PR_AUC=np.nan, ROC_AUC=np.nan,
                     recall=al[y == 1].mean(), FA_per100=100 * (al & (y == 0)).sum() / (y == 0).sum()))
    evrows += event_rows(al, "split 90/10 (current + AMA)", seed)
    log("seed", seed, "split", round(rows[-1]["recall"], 3), round(rows[-1]["FA_per100"], 3))
    append(rows, "exp30_care.csv"); append(evrows, "exp30_care_events.csv")

boot = []
for a, b in [("current", "AMA"), ("locf_ind", "AMA"), ("current", "ev_gate"), ("locf_ind", "ev_gate"), ("AMA", "ev_gate"),
             ("current", "complete"), ("AMA", "complete")]:
    d = bootstrap_diff(y, ds.unit, [preds[(a, s)] for s in range(3)], [preds[(b, s)] for s in range(3)], B=1000, seed=1)
    boot.append(dict(comparison=f"{b} - {a}", **d)); log(b, "-", a, {k: round(v, 4) for k, v in d.items()})
    append(boot, "exp30_care_bootstrap.csv")
log("done")
