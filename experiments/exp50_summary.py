"""exp50 SCANIA: router against its own experts and the exp21 baselines (same trucks, same outer folds, same schedules).
Paired bootstrap over trucks (pooled over seeds) of the PR-AUC difference."""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from pfi.data_scania import load_scania
from pfi.runner import PRED, RES
B = int(os.environ.get("B", 1000)); ds = load_scania(100_000, 24); y, unit = ds.y, ds.unit; seeds = [0, 1, 2]
U = np.unique(unit); iu = {u: np.where(unit == u)[0] for u in U}; rng = np.random.default_rng(0)
S = [np.concatenate([iu[u] for u in rng.choice(U, len(U))]) for _ in range(B)]
ref = {"current readings (expert C)": "exp50_scania_expert_C", "evidence gate (expert H)": "exp50_scania_expert_H",
       "GRU, untuned (expert S)": "exp50_scania_expert_S", "AMA (exp21 cur_last)": "exp21_scania_cur_last",
       "AMA + age (exp21)": "exp21_scania_AMA", "LOCF + indicators (exp21)": "exp21_scania_locf_ind",
       "complete data (exp21)": "exp21_scania_complete"}
rows = []
for m in ["router_CHS", "router_CH"]:
    R = {s: np.load(PRED / f"exp50_scania_{m}_s{s}.npz")["p"] for s in seeds}
    for name, f in ref.items():
        D, obs, lev = [], [], []
        for s in seeds:
            a = np.load(PRED / f"{f}_s{s}.npz")["p"]; r = R[s]; lev.append(ap(y, a))
            obs.append(ap(y, r) - ap(y, a)); D.append([ap(y[i], r[i]) - ap(y[i], a[i]) for i in S])
        D = np.mean(D, 0); p = 2 * min((D <= 0).mean(), (D >= 0).mean())
        rows.append(dict(method=m, versus=name, its_PRAUC=round(np.mean(lev), 4), router_PRAUC=round(np.mean([ap(y, R[s]) for s in seeds]), 4),
                         diff=round(np.mean(obs), 4), ci_lo=round(np.quantile(D, .025), 4), ci_hi=round(np.quantile(D, .975), 4),
                         p=round(max(p, 1 / B), 4), better=f"{sum(o > 0 for o in obs)}/3"))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / "exp50_scania_vs.csv", index=False)
print(pd.read_csv(RES / "exp50_scania.csv").groupby("method").mean(numeric_only=True).round(4).to_string())
