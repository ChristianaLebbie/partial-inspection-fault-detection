"""Equivalence of SELECT and the GRU expert (PREREGISTRATION_router.md, Addendum 1).
TOST at alpha 0.05 from the paired bootstrap over machines (same resamples as exp52_summary: rng 0, B = 1000, pooled
over seeds): equivalent if the 90% interval of SELECT - GRU lies inside (-delta, +delta), delta = r x PR-AUC(GRU),
r = 1% (primary), 0.5% and 2% (sensitivity). Out: results/exp54_equivalence.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from pfi.data import load_ai4i, load_cmapss
from pfi.data_scania import load_scania
from pfi.runner import PRED, RES
B = 1000; rows = []
for d in ["fd003", "fd004", "fd001", "fd002", "ai4i", "scania"]:
    ds = load_ai4i() if d == "ai4i" else load_scania(100_000, 24) if d == "scania" else load_cmapss(d.upper())
    y, unit = ds.y, ds.unit; seeds = range(10) if d == "ai4i" else range(3)
    U = np.unique(unit); iu = {u: np.where(unit == u)[0] for u in U}; rng = np.random.default_rng(0)
    S = [np.concatenate([iu[u] for u in rng.choice(U, len(U))]) for _ in range(B)]
    D, obs, g = [], [], []
    for s in seeds:
        m = np.load(PRED / f"exp52_{d}_SELECT_s{s}.npz")["p"]; r = np.load(PRED / f"exp52_{d}_expert_S_s{s}.npz")["p"]
        g.append(ap(y, r)); obs.append(ap(y, m) - g[-1]); D.append([ap(y[i], m[i]) - ap(y[i], r[i]) for i in S])
    D = np.mean(D, 0); lo, hi = np.quantile(D, .05), np.quantile(D, .95); gru = np.mean(g)
    row = dict(data=d, GRU_PRAUC=round(gru, 4), diff=round(np.mean(obs), 4), ci90_lo=round(lo, 4), ci90_hi=round(hi, 4))
    for r in (0.005, 0.01, 0.02):
        delta = r * gru; row[f"delta_{r:.1%}"] = round(delta, 4); row[f"equivalent_{r:.1%}"] = bool(lo > -delta and hi < delta)
    rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv(RES / "exp54_equivalence.csv", index=False)
