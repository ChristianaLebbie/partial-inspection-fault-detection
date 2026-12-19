"""exp50 SCANIA full fleet: router_CH (experts C and H, no GRU) against its own experts and the exp22 full-fleet
baselines (same trucks, same outer folds, same schedules). Paired bootstrap over trucks, pooled over seeds; Holm over
the three history baselines (AMA, evidence gate, LOCF + indicators)."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from pfi.data_scania import load_scania
from pfi.runner import PRED, RES
B = int(os.environ.get("B", 1000)); ds = load_scania(10_000_000, 24); y, unit = ds.y, ds.unit; seeds = [0, 1, 2]
U, uid = np.unique(unit, return_inverse=True); rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)) for _ in range(B)]   # truck multiplicities


def wap(p, order, w):
    """average precision when record i appears w[i] times (identical to AP on the resampled set, scores without ties)"""
    w = w[order]; yy = y[order]; tp = np.cumsum(w * yy); fp = np.cumsum(w * (1 - yy))
    return (tp / np.maximum(tp + fp, 1) * w * yy).sum() / max((w * yy).sum(), 1)
ref = {"AMA (exp22)": "exp22_scania_full_AMA", "evidence gate (exp22)": "exp22_scania_full_ev_gate",
       "LOCF + indicators (exp22)": "exp22_scania_full_locf_ind", "current readings (exp22)": "exp22_scania_full_current",
       "complete data (exp22)": "exp22_scania_full_complete",
       "expert C (same run)": "exp50_scania_full_expert_C", "expert H (same run)": "exp50_scania_full_expert_H"}
R = {s: np.load(PRED / f"exp50_scania_full_router_CH_s{s}.npz")["p"] for s in seeds}
rows = []
for name, f in ref.items():
    D, obs, lev = [], [], []
    for s in seeds:
        a = np.load(PRED / f"{f}_s{s}.npz")["p"]; r = R[s]; lev.append(ap(y, a))
        obs.append(ap(y, r) - ap(y, a)); oa, orr = np.argsort(-a, kind="stable"), np.argsort(-r, kind="stable")
        D.append([wap(r, orr, w[uid]) - wap(a, oa, w[uid]) for w in W])
    D = np.mean(D, 0); p = 2 * min((D <= 0).mean(), (D >= 0).mean())
    rows.append(dict(versus=name, its_PRAUC=round(np.mean(lev), 4), router_PRAUC=round(np.mean([ap(y, R[s]) for s in seeds]), 4),
                     diff=round(np.mean(obs), 4), ci_lo=round(np.quantile(D, .025), 4), ci_hi=round(np.quantile(D, .975), 4),
                     p=max(p, 1 / B), better=f"{sum(o > 0 for o in obs)}/3"))
    print(rows[-1], flush=True)
T = pd.DataFrame(rows)
prim = T.versus.isin(list(ref)[:3]); ps = T.loc[prim, "p"].values; o = np.argsort(ps); adj = np.empty(len(ps))
run = 0.0
for k, i in enumerate(o):
    run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
T.loc[prim, "p_holm"] = adj
T.to_csv(RES / "exp50_scania_full_vs.csv", index=False)
print(T.to_string(index=False))
