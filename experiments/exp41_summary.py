"""Summary of exp41 (unified baselines): metrics recomputed from the saved predictions, 95% intervals from a bootstrap
over machines (pooled over seeds), paired bootstrap of every input against AMA, Holm correction.

Out: results/exp41_summary.csv (one row per input), results/exp41_vs_AMA.csv (paired differences)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, hidden_mask, visible_mask
from pfi.evaluate import holm
from pfi.runner import PRED, RES, log

B = 2000
CAUSAL = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}
LABELS = {"xgb_native": "Current readings, XGBoost native missing handling",
          "lgbm_native": "Current readings, LightGBM native missing handling",
          "mean_ind": "Mean imputation + indicators", "median_ind": "Median imputation + indicators",
          "knn_ind": "k-NN imputation + indicators", "locf": "LOCF", "locf_ind": "LOCF + indicators",
          "locf_ind_time": "LOCF + indicators + temporal features (age, change)",
          "simple_gru": "Simple sequence model (GRU)", "grud": "GRU-D",
          "AMA": "AMA (current + last value)", "AMA_lgbm": "AMA with LightGBM",
          "r2_gate": "AMA + age with R2 gate", "ev_gate": "Static evidence gate", "complete": "Complete data (reference)"}
ORDER = list(LABELS)

ds = load_ai4i(); y = ds.y; unit = ds.unit; mode = ds.meta["mode"]; n = len(y)
masks = {}
for seed in range(10):
    sch = ai4i_realistic(ds, 100 + seed); hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch)
    fully = np.array([h and not (CAUSAL[m] & set(ds.groups[g])) for h, m, g in zip(hid, mode, sch)])
    masks[seed] = dict(hidden=hid, visible=vis, fully=fully, partly=hid & ~fully)

P = {}
for f in PRED.glob("exp41_*_s*.npz"):
    m, s = f.stem[len("exp41_"):].rsplit("_s", 1); z = np.load(f); P[(m, int(s))] = (z["p"], z["alarm"])
methods = [m for m in ORDER if any(k[0] == m for k in P)]
uniq = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in uniq}; rng = np.random.default_rng(1)
draws = [np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(B)]


def measures(p, a, mk, ii=None):
    ii = np.arange(n) if ii is None else ii
    yy, pp, aa = y[ii], p[ii], a[ii]; out = dict(PR_AUC=average_precision_score(yy, pp))
    keep = mk["hidden"][ii] | (yy == 0); out["PR_AUC_hidden"] = average_precision_score(yy[keep], pp[keep])
    for k in ("hidden", "partly", "fully", "visible"):
        sel = mk[k][ii]; out[f"recall_{k}"] = aa[sel].mean() if sel.any() else np.nan
    out["recall_all"] = aa[yy == 1].mean(); out["FA_per100"] = 100 * aa[yy == 0].mean()
    return out


CACHE = {}


def boot(m, s):
    """measures of input m, seed s on every bootstrap draw (computed once)"""
    if (m, s) not in CACHE:
        CACHE[(m, s)] = pd.DataFrame([measures(*P[(m, s)], masks[s], ii) for ii in draws])
    return CACHE[(m, s)]


rows, diffs = [], []
for m in ["AMA"] + [x for x in methods if x != "AMA"]:
    seeds = sorted(s for (mm, s) in P if mm == m)
    obs = pd.DataFrame([measures(*P[(m, s)], masks[s]) for s in seeds])
    bs = sum(boot(m, s) for s in seeds) / len(seeds)
    r = dict(input=m, label=LABELS[m], seeds=len(seeds))
    for k in obs.columns:
        r[k] = obs[k].mean(); r[f"{k}_sd"] = obs[k].std(); r[f"{k}_lo"], r[f"{k}_hi"] = np.nanpercentile(bs[k], [2.5, 97.5])
    rows.append(r); log(m, len(seeds), "seeds", round(r["PR_AUC"], 3), round(r["recall_hidden"], 3))
    if m != "AMA":
        common = [s for s in seeds if ("AMA", s) in P]
        o = pd.DataFrame([measures(*P[(m, s)], masks[s]) for s in common]).mean() - \
            pd.DataFrame([measures(*P[("AMA", s)], masks[s]) for s in common]).mean()
        D = sum(boot(m, s) - boot("AMA", s) for s in common) / len(common)
        for k in ("PR_AUC", "PR_AUC_hidden", "recall_hidden", "recall_fully", "recall_visible"):
            lo, hi = np.nanpercentile(D[k], [2.5, 97.5]); d = D[k].dropna()
            diffs.append(dict(input=m, measure=k, seeds=len(common), diff=o[k], lo=lo, hi=hi,
                              p=max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / B)))
pd.DataFrame(rows).to_csv(RES / "exp41_summary.csv", index=False)
D = pd.DataFrame(diffs)
for k, g in D.groupby("measure"):
    D.loc[g.index, "p_holm"] = holm(g.p.values)
D.to_csv(RES / "exp41_vs_AMA.csv", index=False); log("done")
