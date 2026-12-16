"""Prof. Xu's comments of 16 Dec 2026, requirement 3: ablation of the gate that decides which histories are kept.

Four gates on the same history input (current readings + last earlier reading of the kept sensors = AMA when all
sensors are kept), same schedules, folds, classifier (XGBoost, thesis settings) and threshold rule:
  no gate        AMA: the last reading of every sensor is kept
  R^2 gate       reconstruction gate of Chapter 5 (keep a sensor's last reading up to the age at which its
                 training R^2 for reconstructing the current value stays >= 0.5)
  evidence gate  static evidence gate (Definition 3.x, Algorithm 1): keep sensor j iff E_hat_j >= 0.5 on the
                 training records of the fold
  Oracle gate    upper reference that is NOT a usable method: the set of kept sensors is chosen with the TEST
                 labels. AI4I-PMDI (5 sensors): the best of all 2^5 = 32 subsets by pooled test PR-AUC.
                 C-MAPSS FD002 (14 sensors): drop-one oracle, i.e. a sensor's history is dropped iff dropping it
                 alone raises the test PR-AUC; the final subset is then re-evaluated.
Datasets: AI4I-PMDI, realistic schedule, seeds 0-9 (as exp31); C-MAPSS FD002 raw and normalised within operating
condition (training statistics only), uniform schedule, seeds 0-2 (as exp25).
Measures: PR-AUC, PR-AUC on hidden faults (AI4I), recall at 1 false alarm per 100 normal records (threshold from the
inner out-of-fold predictions on training machines), paired bootstrap over machines (2,000 resamples) for each gate
against no gate and against the evidence gate.
Real data (why no gain): estimated evidence E_hat_j of every sensor on MetroPT-3 and CARE wind farm A.

Out: results/exp43_gate_ablation.csv, exp43_gate_ablation_bootstrap.csv, exp43_oracle_subsets.csv,
     exp43_realdata_evidence.csv
"""
import itertools
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss, load_metropt
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask
from pfi.history import past_features
from pfi.methods import build_features, condition_normalise, _cols, gate, horizons, reliability_table
from pfi.strong import kept_sensors, evidence_table
from pfi.evaluate import cv_predict, bootstrap_diff, XGB
from pfi.runner import append, log

NJOBS = int(os.environ.get("NJOBS", 4)); PARAMS = dict(XGB, n_jobs=NJOBS)
PART = os.environ.get("PART", "all")
SUF = "" if PART in ("all", "ai4i") else f"_{PART}"   # separate files when parts run in parallel
rows, boot, orc = [], [], []


def fa_recall(res, y, target=1.0):
    alarm = np.zeros(len(y), bool)
    for k, inn in enumerate(res["inner"]):
        thr = np.quantile(inn["p"][y[inn["idx"]] == 0], 1 - target / 100, method="higher")
        alarm[res["fold"] == k] = res["p"][res["fold"] == k] > thr
    return alarm


def subset_build(get, keep):
    def b(tr):
        X, H, static = get(tr)
        return pd.concat([X, _cols(H, "last", list(keep)), static], axis=1)
    return b


def run_dataset(name, ds, seeds, sched, static, normalise):
    cond = ds.static["cond"].to_numpy() if "cond" in ds.static else None
    preds = {}
    for seed in seeds:
        X0 = apply_schedule(ds.X, sched(seed), ds.groups); H0 = past_features(X0, ds.unit, ds.order, stats=("last", "stale"))
        cache = {}

        def get(tr):
            if not normalise:
                return X0, H0, static
            key = (len(tr), int(tr[0]), int(tr[-1]))
            if key not in cache:
                Z = condition_normalise(X0, cond, tr); cache.clear()
                cache[key] = (Z, past_features(Z, ds.unit, ds.order, stats=("last", "stale")))
            Z, Hz = cache[key]; return Z, Hz, static

        sensors = list(ds.X.columns)
        hidden = hidden_mask(ds, sched(seed)) if name == "AI4I-PMDI" else None

        def ev_build(tr):
            X, H, st = get(tr); keep = kept_sensors(X, H, ds.y, tr)
            return pd.concat([X, _cols(H, "last", keep), st], axis=1)

        def r2_build(tr):
            # R^2 gate of Chapter 5 applied to the same AMA input (no age column), so the four gates differ only in
            # which last readings are kept: last_j is kept iff its age is within sensor j's training R^2 horizon
            X, H, st = get(tr); hz = horizons(reliability_table(X, H, tr), 0.5)
            G = gate(H, X, hz)[[f"last_{c}" for c in X.columns]]
            return pd.concat([X, G, st], axis=1)

        # --- Oracle: choose the kept set with the test labels (inner=False, PR-AUC only)
        score = lambda keep: average_precision_score(ds.y, cv_predict(ds, subset_build(get, keep), seed, inner=False, params=PARAMS)["p"])
        if len(sensors) <= 6:
            cand = [c for r in range(len(sensors) + 1) for c in itertools.combinations(sensors, r)]
            sc = {c: score(c) for c in cand}; best = max(sc, key=sc.get)
            for c, v in sc.items():
                orc.append(dict(dataset=name, seed=seed, kept="+".join(c) or "(none)", PR_AUC=v))
        else:
            base = score(tuple(sensors)); drop = []
            for c in sensors:
                v = score(tuple(s for s in sensors if s != c))
                orc.append(dict(dataset=name, seed=seed, kept=f"all but {c}", PR_AUC=v, PR_AUC_all=base))
                if v > base:
                    drop.append(c)
            best = tuple(s for s in sensors if s not in drop)
        append(orc, f"exp43_oracle_subsets{SUF}.csv")
        log(name, seed, "oracle keeps", best)

        X, H, _ = get(np.arange(len(ds.y)))
        gates = {"no gate (AMA)": subset_build(get, tuple(sensors)), "R2 gate": r2_build,
                 "evidence gate": ev_build, "Oracle gate": subset_build(get, best)}
        for g, b in gates.items():
            res = cv_predict(ds, b, seed, inner=True, params=PARAMS); p = res["p"]; preds[(g, seed)] = p
            alarm = fa_recall(res, ds.y); r = dict(dataset=name, seed=seed, gate=g, PR_AUC=average_precision_score(ds.y, p),
                                                    recall_at_FA1=alarm[ds.y == 1].mean(), FA_realised=100 * alarm[ds.y == 0].mean())
            if g == "Oracle gate":
                r["kept"] = "+".join(best)
            if g == "evidence gate":   # kept sets per fold
                r["kept"] = " | ".join("+".join(kept_sensors(*get(inn["idx"])[:2], ds.y, inn["idx"])) for inn in res["inner"])
            if hidden is not None:
                keep = hidden | (ds.y == 0)
                r.update(PR_AUC_hidden=average_precision_score(ds.y[keep], p[keep]), recall_hidden_at_FA1=alarm[hidden].mean())
            rows.append(r); log(name, seed, g, round(r["PR_AUC"], 4)); append(rows, f"exp43_gate_ablation{SUF}.csv")
    for a, b in [("no gate (AMA)", "evidence gate"), ("no gate (AMA)", "R2 gate"), ("no gate (AMA)", "Oracle gate"),
                 ("R2 gate", "evidence gate"), ("evidence gate", "Oracle gate")]:
        d = bootstrap_diff(ds.y, ds.unit, [preds[(a, s)] for s in seeds], [preds[(b, s)] for s in seeds], B=2000, seed=1)
        boot.append(dict(dataset=name, comparison=f"{b} - {a}", **d)); append(boot, f"exp43_gate_ablation_bootstrap{SUF}.csv")
        log(name, b, "-", a, {k: round(v, 4) for k, v in d.items()})


if PART in ("all", "ai4i"):
    ds = load_ai4i()
    run_dataset("AI4I-PMDI", ds, list(range(10)), lambda s: ai4i_realistic(ds, 100 + s), ds.static, False)
if PART in ("all", "fd002"):
    cm = load_cmapss("FD002"); st = pd.get_dummies(cm.static["cond"].astype(str), prefix="cond", dtype=float)
    run_dataset("C-MAPSS FD002 raw", cm, [0, 1, 2], lambda s: random_mix(cm, 100 + s), st, False)
    run_dataset("C-MAPSS FD002 normalised", cm, [0, 1, 2], lambda s: random_mix(cm, 100 + s), st, True)
if PART in ("all", "real"):
    out = []
    loaders = {"MetroPT-3": lambda: load_metropt()}
    try:
        from pfi.data_care import load_care
        loaders["CARE wind farm A"] = lambda: load_care("A")
    except Exception as e:  # noqa
        log("CARE not available", e)
    for name, ld in loaders.items():
        d = ld(); n = len(d.y)
        for seed in [0, 1, 2]:
            X = apply_schedule(d.X, random_mix(d, 100 + seed), d.groups); H = past_features(X, d.unit, d.order, stats=("last",))
            t = evidence_table(X, H, d.y, np.arange(n))
            for c, r in t.iterrows():
                out.append(dict(dataset=name, seed=seed, sensor=c, **r.to_dict()))
            log(name, seed, "E_hat min", round(t.E.min(), 3), "median", round(t.E.median(), 3), "n<0.5:", int((t.E < 0.5).sum()), "of", len(t))
        pd.DataFrame(out).to_csv(Path(__file__).resolve().parents[1] / "results" / "exp43_realdata_evidence.csv", index=False)
log("done")
