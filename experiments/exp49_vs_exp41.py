"""exp49 router (AI4I-PMDI) against every exp41 baseline on the same schedules: paired machine bootstrap of PR-AUC."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from pfi.data import load_ai4i
from pfi.runner import PRED, RES
B = int(os.environ.get("B", 500)); ds = load_ai4i(); y, unit = ds.y, ds.unit
U = np.unique(unit); iu = {u: np.where(unit == u)[0] for u in U}; rng = np.random.default_rng(0)
S = [np.concatenate([iu[u] for u in rng.choice(U, len(U))]) for _ in range(B)]
base = ["AMA", "AMA_lgbm", "ev_gate", "r2_gate", "locf", "locf_ind", "locf_ind_time", "knn_ind", "mean_ind",
        "median_ind", "xgb_native", "lgbm_native", "simple_gru", "grud", "complete"]
seeds = range(10); rows = []
R = {s: np.load(PRED / f"exp49_ai4i_router_CHS_s{s}.npz")["p"] for s in seeds}
for b in base:
    fs = [PRED / f"exp41_{b}_s{s}.npz" for s in seeds]
    if not all(f.exists() for f in fs): print("skip", b); continue
    D, obs, lev = [], [], []
    for s, f in zip(seeds, fs):
        a = np.load(f)["p"]; r = R[s]; lev.append(ap(y, a))
        obs.append(ap(y, r) - ap(y, a)); D.append([ap(y[i], r[i]) - ap(y[i], a[i]) for i in S])
    D = np.mean(D, 0); p = 2 * min((D <= 0).mean(), (D >= 0).mean())
    rows.append(dict(baseline=b, baseline_PRAUC=round(np.mean(lev), 3), router_PRAUC=round(np.mean([ap(y, R[s]) for s in seeds]), 3),
                     diff=round(np.mean(obs), 4), ci_lo=round(np.quantile(D, .025), 4), ci_hi=round(np.quantile(D, .975), 4),
                     p=round(max(p, 1 / B), 4), better=f"{sum(o > 0 for o in obs)}/10"))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / "exp49_ai4i_vs_exp41.csv", index=False)
