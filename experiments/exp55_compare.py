"""Full-fleet SCANIA: router_CH (exp50 FULL) against the GRU (exp55), paired by record. Two-sided paired bootstrap over
trucks (B = 1000, pooled over seeds; weighted form, identical to resampling trucks) and TOST equivalence with the
Addendum-1 margins (0.5%, 1%, 2% of the GRU's PR-AUC). Out: results/exp55_scania_full_vs_gru.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from pfi.data_scania import load_scania
from pfi.runner import PRED, RES
B = 1000; ds = load_scania(10_000_000, 24); y, unit = ds.y, ds.unit; seeds = [0, 1, 2]
U, uid = np.unique(unit, return_inverse=True); rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)) for _ in range(B)]


def wap(order, w):
    w = w[order]; yy = y[order]; tp = np.cumsum(w * yy); fp = np.cumsum(w * (1 - yy))
    return (tp / np.maximum(tp + fp, 1) * w * yy).sum() / max((w * yy).sum(), 1)


D, obs, g, rr = [], [], [], []
for s in seeds:
    r = np.load(PRED / f"exp50_scania_full_router_CH_s{s}.npz")["p"]; a = np.load(PRED / f"exp55_scania_full_gru_s{s}.npz")["p"]
    g.append(ap(y, a)); rr.append(ap(y, r)); obs.append(rr[-1] - g[-1])
    oa, orr = np.argsort(-a, kind="stable"), np.argsort(-r, kind="stable")
    D.append([wap(orr, w[uid]) - wap(oa, w[uid]) for w in W])
D = np.mean(D, 0); gru = np.mean(g)
row = dict(router_PRAUC=round(np.mean(rr), 4), GRU_PRAUC=round(gru, 4), diff=round(np.mean(obs), 4),
           ci95_lo=round(np.quantile(D, .025), 4), ci95_hi=round(np.quantile(D, .975), 4),
           p=max(2 * min((D <= 0).mean(), (D >= 0).mean()), 1 / B), better=f"{sum(o > 0 for o in obs)}/3",
           ci90_lo=round(np.quantile(D, .05), 4), ci90_hi=round(np.quantile(D, .95), 4))
for q in (0.005, 0.01, 0.02):
    row[f"equivalent_{q:.1%}"] = bool(row["ci90_lo"] > -q * gru and row["ci90_hi"] < q * gru)
pd.DataFrame([row]).to_csv(RES / "exp55_scania_full_vs_gru.csv", index=False); print(row)
