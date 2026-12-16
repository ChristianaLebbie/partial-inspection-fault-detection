"""Prof. Xu's comments of 16 Dec 2026, requirement 2(3), second round: a SYSTEMATIC experiment on continuous missing
observations and on changes of the inspection scheme, measuring both the evidence retention rate E and the actual
detection gain of history, so that failure thresholds can be read off curves.

Part A (outage grid). For every dataset, inspection schedule, outage rate and mean outage length, on the same records:
  * E per sensor (offline: last earlier reading vs true current value, records where the sensor is missing now),
    plus the mean age of the last reading;
  * PR-AUC of three inputs under the thesis protocol (XGBoost thesis setting, 5-fold CV grouped by machine):
    current readings only, AMA, static evidence gate (sensors chosen on training machines).
  Grid: mean outage length 0, 2, 5, 10, 20, 40, 80, 160 consecutive inspections, outage rate 0.3 (share of
  inspections inside an outage) for every schedule; rates 0.1 and 0.5 in addition for the main schedule;
  schedules: AI4I-PMDI realistic, uniform, A-heavy, C-heavy, rare-C, round-robin; C-MAPSS uniform, A-heavy, C-heavy,
  round-robin; datasets AI4I-PMDI, C-MAPSS FD001, FD002 (normalised within operating condition, training statistics).
Part B (schedule change). Training machines are inspected under schedule a, test machines under schedule b (all
  ordered pairs). The gate's kept sensors are estimated under a; E is measured under b.

Seeds 0-2. Predictions are saved so that exp45_summary.py can bootstrap the gains over machines.
Run:  DATA=ai4i PART=A python experiments/exp45_missing_schedule_grid.py      (PART = A or B; DATA = ai4i/fd001/fd002)
Out:  results/exp45_<PART>_<DATA>.csv, results/predictions/exp45/*.npz
"""
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, round_robin, apply_schedule, add_outages, hidden_mask
from pfi.history import past_features
from pfi.methods import condition_normalise, _cols
from pfi.strong import kept_sensors
from pfi.runner import log, RES, PRED

NJOBS = int(os.environ.get("NJOBS", 2))
DATA = os.environ.get("DATA", "ai4i"); PART = os.environ.get("PART", "A")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
LENGTHS = [int(s) for s in os.environ.get("LENGTHS", "0,2,5,10,20,40,80,160").split(",")]
XGBP = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, eval_metric="logloss", verbosity=0,
            n_jobs=NJOBS, tree_method="hist")
OUT = PRED / "exp45"; OUT.mkdir(exist_ok=True)

if DATA == "ai4i":
    ds = load_ai4i(); static = ds.static.astype(float)
    SCHED = {"realistic": lambda s: ai4i_realistic(ds, 100 + s), "uniform": lambda s: random_mix(ds, 100 + s),
             "A-heavy": lambda s: random_mix(ds, 100 + s, [0.6, 0.2, 0.2]), "C-heavy": lambda s: random_mix(ds, 100 + s, [0.2, 0.2, 0.6]),
             "rare-C": lambda s: random_mix(ds, 100 + s, [0.45, 0.45, 0.10]), "round-robin": lambda s: round_robin(ds, 100 + s)}
    MAIN = "realistic"
else:
    ds = load_cmapss(DATA.upper())
    static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
    SCHED = {"uniform": lambda s: random_mix(ds, 100 + s), "A-heavy": lambda s: random_mix(ds, 100 + s, [0.6, 0.2, 0.2]),
             "C-heavy": lambda s: random_mix(ds, 100 + s, [0.2, 0.2, 0.6]), "round-robin": lambda s: round_robin(ds, 100 + s)}
    MAIN = "uniform"
MULTI = DATA == "fd002"; cond = ds.static["cond"].to_numpy() if MULTI else None
y, unit = ds.y, ds.unit; n = len(y); ALL = np.arange(n)


def sep(v, yy):
    ok = ~np.isnan(v)
    if ok.sum() < 30 or len(np.unique(yy[ok])) < 2:
        return np.nan
    return 2 * abs(roc_auc_score(yy[ok], v[ok]) - 0.5)


def evidence(X, H, Xtrue):
    """Offline E per sensor on records where the sensor is missing now and has a last reading."""
    out = {}
    for c in X.columns:
        last = H[f"last_{c}"].to_numpy(float); base = X[c].isna().to_numpy() & ~np.isnan(last)
        if y[base].sum() < 5:
            out[c] = (np.nan, np.nan); continue
        st, sl = sep(Xtrue[c].to_numpy(float)[base], y[base]), sep(last[base], y[base])
        E = sl / st if (not np.isnan(st) and st >= 0.02 and not np.isnan(sl)) else np.nan
        out[c] = (E, float(np.nanmean(H[f"stale_{c}"].to_numpy(float)[base])))
    return out


def fit(F, a, b, seed):
    m = xgb.XGBClassifier(**XGBP, random_state=seed); m.fit(F.iloc[a], y[a])
    return m.predict_proba(F.iloc[b])[:, 1]


def cv(seed, Xtr_view, Xte_view, Htr, Hte, kept_from):
    """Three inputs under grouped 5-fold CV; training rows use the *_tr views, test rows the *_te views."""
    s = list(Xtr_view.columns); P = {k: np.full(n, np.nan) for k in ("current", "AMA", "ev_gate")}; kept_log = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), y, unit):
        if MULTI:
            Ztr = condition_normalise(Xtr_view, cond, tr); Zte = condition_normalise(Xte_view, cond, tr)
            Htr_ = past_features(Ztr, unit, ds.order, stats=("last", "stale")); Hte_ = past_features(Zte, unit, ds.order, stats=("last", "stale"))
        else:
            Ztr, Zte, Htr_, Hte_ = Xtr_view, Xte_view, Htr, Hte
        keep = kept_sensors(Ztr, Htr_, y, tr); kept_log.append("+".join(keep))
        mk = {"current": lambda Z, H: pd.concat([Z, static], axis=1),
              "AMA": lambda Z, H: pd.concat([Z, _cols(H, "last", s), static], axis=1),
              "ev_gate": lambda Z, H: pd.concat([Z, _cols(H, "last", keep), static], axis=1)}
        for k, f in mk.items():
            Ftr, Fte = f(Ztr, Htr_), f(Zte, Hte_)
            F = Ftr.copy(); F.iloc[te] = Fte.iloc[te].to_numpy()
            P[k][te] = fit(F, tr, te, seed)
    return P, kept_log


def scores(P, sch):
    r = {f"PR_{k}": average_precision_score(y, p) for k, p in P.items()}
    if DATA == "ai4i":
        hid = hidden_mask(ds, sch); keep = hid | (y == 0)
        r.update({f"PRh_{k}": average_precision_score(y[keep], p[keep]) for k, p in P.items()})
    return r


rows = []
csv = RES / f"exp45_{PART}_{DATA}{os.environ.get('TAG', '')}.csv"
for seed in SEEDS:
    for sname, mk in SCHED.items():
        sch = mk(seed); X0 = apply_schedule(ds.X, sch, ds.groups)
        if PART == "A":
            rates = [0.1, 0.3, 0.5] if sname == MAIN else [0.3]
            for rate in rates:
                for L in LENGTHS:
                    if L == 0 and rate != 0.3:
                        continue
                    tag = f"{DATA}_{sname}_r{rate}_L{L}_s{seed}"
                    if (OUT / f"{tag}.npz").exists():
                        continue
                    t0 = time.time()
                    X = add_outages(X0, ds, L, rate, 1000 + seed) if L else X0
                    Xe = condition_normalise(X, cond, ALL) if MULTI else X          # offline E only
                    Xt = condition_normalise(ds.X.astype(float), cond, ALL) if MULTI else ds.X.astype(float)
                    He = past_features(Xe, unit, ds.order, stats=("last", "stale"))
                    ev = evidence(Xe, He, Xt)
                    H = past_features(X, unit, ds.order, stats=("last", "stale"))
                    P, kept = cv(seed, X, X, H, H, None)
                    np.savez_compressed(OUT / f"{tag}.npz", **P)
                    r = dict(dataset=DATA, schedule=sname, rate=rate, L=L, seed=seed, missing_share=float(X.isna().to_numpy().mean()),
                             kept=kept[0], kept_all_folds=len(set(kept)) == 1, **scores(P, sch))
                    for c, (E, age) in ev.items():
                        r[f"E_{c}"] = E; r[f"age_{c}"] = age
                    rows.append(r); pd.DataFrame(rows).to_csv(csv, index=False)
                    log(tag, {k: round(v, 3) for k, v in r.items() if k.startswith("PR")}, f"{time.time() - t0:.0f}s")
        else:   # PART B: train under sname, test under every schedule
            Htr = past_features(X0, unit, ds.order, stats=("last", "stale"))
            for tname, mk2 in SCHED.items():
                tag = f"B_{DATA}_{sname}_to_{tname}_s{seed}"
                if (OUT / f"{tag}.npz").exists():
                    continue
                t0 = time.time(); sch_t = mk2(seed); Xte = apply_schedule(ds.X, sch_t, ds.groups)
                Hte = past_features(Xte, unit, ds.order, stats=("last", "stale"))
                Xe = condition_normalise(Xte, cond, ALL) if MULTI else Xte
                Xt = condition_normalise(ds.X.astype(float), cond, ALL) if MULTI else ds.X.astype(float)
                ev = evidence(Xe, past_features(Xe, unit, ds.order, stats=("last", "stale")), Xt)
                P, kept = cv(seed, X0, Xte, Htr, Hte, None)
                np.savez_compressed(OUT / f"{tag}.npz", **P)
                r = dict(dataset=DATA, train_schedule=sname, test_schedule=tname, seed=seed, kept=kept[0], **scores(P, sch_t))
                for c, (E, age) in ev.items():
                    r[f"E_{c}"] = E
                rows.append(r); pd.DataFrame(rows).to_csv(csv, index=False)
                log(tag, {k: round(v, 3) for k, v in r.items() if k.startswith("PR")}, f"{time.time() - t0:.0f}s")
log("done")
