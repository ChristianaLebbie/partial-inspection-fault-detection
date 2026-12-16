"""Summary of exp44 (strong baselines): metrics from saved predictions, 95% intervals from a bootstrap over machines
(pooled over seeds), paired bootstrap of every input against AMA under the same treatment, Holm correction.

"best" = in each outer fold, the classifier family with the highest validation PR-AUC (chosen on validation machines
of that fold's training part; test machines never used). Its own fold-specific threshold is used.

Run:  DATA=ai4i python experiments/exp44_summary.py
Out:  results/exp44_<data>_summary.csv   one row per (input, family incl. best): mean over seeds, sd, 95% interval
      results/exp44_<data>_vs_AMA.csv    paired differences against AMA (same family / best), Holm per measure+family
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, hidden_mask, visible_mask
from pfi.evaluate import holm
from pfi.runner import PRED, RES, log

DATA = os.environ.get("DATA", "ai4i"); B = int(os.environ.get("B", 2000))
BOOT_FAMS = os.environ.get("BOOT_FAMS", "best,xgb").split(",")   # families with bootstrap intervals
FAMS = ["xgb", "lgbm", "logreg", "rf", "hgb", "mlp"]
CAUSAL = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}
ds = load_ai4i() if DATA == "ai4i" else load_cmapss(DATA.upper())
y, unit = ds.y, ds.unit; n = len(y)

# ------------------------------------------------------------------ predictions
P = {}   # (input, family, seed) -> (p, alarm)
for f in PRED.glob(f"exp44_{DATA}_*_s*.npz"):
    stem, s = f.stem[len(f"exp44_{DATA}_"):].rsplit("_s", 1)
    inp, fam = stem.rsplit("_", 1); z = np.load(f)
    if fam == "seq":
        fam = "best"                     # a sequence model is its own (tuned) family
    thr = z["thr"]; fold = z["fold"]; alarm = z["p"] > thr[fold]
    P[(inp, fam, int(s))] = (z["p"], alarm, z["val"], fold, thr)
# best family per fold
for inp, s in {(k[0], k[2]) for k in P if k[1] in FAMS}:
    have = [f for f in FAMS if (inp, f, s) in P]
    if len(have) < len(FAMS):
        continue
    fold = P[(inp, have[0], s)][3]; p = np.full(n, np.nan); a = np.zeros(n, bool); chosen = []
    for k in range(5):
        f = max(have, key=lambda f: P[(inp, f, s)][2][k]); sel = fold == k; chosen.append(f)
        p[sel] = P[(inp, f, s)][0][sel]; a[sel] = P[(inp, f, s)][1][sel]
    P[(inp, "best", s)] = (p, a, None, fold, None); P[(inp, "chosen", s)] = chosen

masks = {}
if DATA == "ai4i":
    mode = ds.meta["mode"]
    for seed in range(10):
        sch = ai4i_realistic(ds, 100 + seed); hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch)
        fully = np.array([h and not (CAUSAL[m] & set(ds.groups[g])) for h, m, g in zip(hid, mode, sch)])
        masks[seed] = dict(hidden=hid, visible=vis, fully=fully)


def measures(p, a, s, ii=None):
    ii = np.arange(n) if ii is None else ii
    yy, pp, aa = y[ii], p[ii], a[ii]
    out = dict(PR_AUC=average_precision_score(yy, pp), recall_all=aa[yy == 1].mean(), FA_per100=100 * aa[yy == 0].mean())
    if DATA == "ai4i":
        mk = masks[s]; keep = mk["hidden"][ii] | (yy == 0)
        out["PR_AUC_hidden"] = average_precision_score(yy[keep], pp[keep])
        for k in ("hidden", "fully", "visible"):
            sel = mk[k][ii]; out[f"recall_{k}"] = aa[sel].mean() if sel.any() else np.nan
    return out


uniq = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in uniq}; rng = np.random.default_rng(1)
draws = [np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(B)]
CACHE = {}


BOOTDIR = PRED / "exp44_boot"; BOOTDIR.mkdir(exist_ok=True)


def boot(inp, fam, s):
    """bootstrap table of the measures; cached on disk (same draws for the same B, so reruns reuse it)"""
    if (inp, fam, s) not in CACHE:
        f = BOOTDIR / f"{DATA}_{inp}_{fam}_s{s}_B{B}.csv"
        if f.exists():
            CACHE[(inp, fam, s)] = pd.read_csv(f)
        else:
            p, a = P[(inp, fam, s)][:2]
            CACHE[(inp, fam, s)] = pd.DataFrame([measures(p, a, s, ii) for ii in draws]); CACHE[(inp, fam, s)].to_csv(f, index=False)
    return CACHE[(inp, fam, s)]


inputs = sorted({k[0] for k in P if k[1] != "chosen"})
rows, diffs = [], []
for inp in inputs:
    for fam in ["best"] + FAMS:
        seeds = sorted(s for (i, f, s) in [k for k in P if len(k) == 3] if i == inp and f == fam)
        if not seeds:
            continue
        obs = pd.DataFrame([measures(*P[(inp, fam, s)][:2], s) for s in seeds])
        r = dict(input=inp, family=fam, seeds=len(seeds))
        if fam == "best" and (inp, "chosen", seeds[0]) in P:
            ch = sum((P[(inp, "chosen", s)] for s in seeds), []); r["chosen"] = pd.Series(ch).value_counts().to_dict()
        do_boot = fam in BOOT_FAMS
        bs = sum(boot(inp, fam, s) for s in seeds) / len(seeds) if do_boot else None
        for k in obs.columns:
            r[k] = obs[k].mean(); r[f"{k}_sd"] = obs[k].std()
            if do_boot:
                r[f"{k}_lo"], r[f"{k}_hi"] = np.nanpercentile(bs[k], [2.5, 97.5])
        rows.append(r)
        if do_boot and inp != "AMA" and any(("AMA", fam, s) in P for s in seeds):
            common = [s for s in seeds if ("AMA", fam, s) in P]
            o = pd.DataFrame([measures(*P[(inp, fam, s)][:2], s) for s in common]).mean() - \
                pd.DataFrame([measures(*P[("AMA", fam, s)][:2], s) for s in common]).mean()
            D = sum(boot(inp, fam, s) - boot("AMA", fam, s) for s in common) / len(common)
            for k in obs.columns:
                if k == "FA_per100":
                    continue
                lo, hi = np.nanpercentile(D[k], [2.5, 97.5]); d = D[k].dropna()
                diffs.append(dict(input=inp, family=fam, measure=k, seeds=len(common), diff=o[k], lo=lo, hi=hi,
                                  p=max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / B)))
        log(DATA, inp, fam, len(seeds), "seeds", round(r["PR_AUC"], 3))
pd.DataFrame(rows).to_csv(RES / f"exp44_{DATA}_summary.csv", index=False)
D = pd.DataFrame(diffs)
if len(D):
    for _, g in D.groupby(["family", "measure"]):
        D.loc[g.index, "p_holm"] = holm(g.p.values)
D.to_csv(RES / f"exp44_{DATA}_vs_AMA.csv", index=False); log("done")
