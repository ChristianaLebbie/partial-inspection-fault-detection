"""exp49 router_CHS (C-MAPSS) against every exp44 input, each in its STRONGEST classifier family (highest mean PR-AUC
over seeds, i.e. the hardest version to beat). Paired bootstrap over engines, pooled over seeds."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from pfi.data import load_cmapss
from pfi.runner import PRED, RES
B = int(os.environ.get("B", 1000)); rows = []
for d in ["fd001", "fd002"]:
    ds = load_cmapss(d.upper()); y, unit = ds.y, ds.unit; seeds = [0, 1, 2]
    U = np.unique(unit); iu = {u: np.where(unit == u)[0] for u in U}; rng = np.random.default_rng(0)
    S = [np.concatenate([iu[u] for u in rng.choice(U, len(U))]) for _ in range(B)]
    R = {s: np.load(PRED / f"exp49_{d}_router_CHS_s{s}.npz")["p"] for s in seeds}
    for inp in ["AMA", "ev_gate", "locf_ind", "locf_ind_time", "knn_ind", "window", "current", "complete"]:
        best = max(["xgb", "lgbm", "hgb", "rf", "mlp", "logreg"],
                   key=lambda f: np.mean([ap(y, np.load(PRED / f"exp44_{d}_{inp}_{f}_s{s}.npz")["p"]) for s in seeds]))
        D, obs, lev = [], [], []
        for s in seeds:
            a = np.load(PRED / f"exp44_{d}_{inp}_{best}_s{s}.npz")["p"]; r = R[s]; lev.append(ap(y, a))
            obs.append(ap(y, r) - ap(y, a)); D.append([ap(y[i], r[i]) - ap(y[i], a[i]) for i in S])
        D = np.mean(D, 0); p = 2 * min((D <= 0).mean(), (D >= 0).mean())
        rows.append(dict(data=d, baseline=inp, family=best, its_PRAUC=round(np.mean(lev), 4), router=round(np.mean([ap(y, R[s]) for s in seeds]), 4),
                         diff=round(np.mean(obs), 4), ci_lo=round(np.quantile(D, .025), 4), ci_hi=round(np.quantile(D, .975), 4),
                         p=round(max(p, 1 / B), 4), better=f"{sum(o > 0 for o in obs)}/3"))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / "exp49_cmapss_vs_exp44.csv", index=False)
