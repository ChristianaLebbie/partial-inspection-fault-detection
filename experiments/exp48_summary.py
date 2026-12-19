"""exp48 summary: three-expert router against the strongest existing solutions, same schedules and outer folds.
Paired bootstrap over machines (pooled over seeds, B resamples) of the PR-AUC difference, plus fault recall at the
realised false-alarm rate, against: tuned GRU (exp44 gru_plus), tuned GRU-D (exp44 grud), AMA (exp47, XGBoost).
Run: DATA=fd001 python experiments/exp48_summary.py"""
import glob
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss
from pfi.runner import RES, PRED

DATA = os.environ.get("DATA", "fd001"); EXP = os.environ.get("EXP", "exp48"); B = int(os.environ.get("B", 1000))
ds = load_ai4i() if DATA == "ai4i" else load_cmapss(DATA.upper()); y, unit = ds.y, ds.unit
df = pd.concat([pd.read_csv(f) for f in glob.glob(str(RES / f"{EXP}_{DATA}*.csv"))])
seeds = sorted(df.seed.unique())
print(DATA, "seeds", seeds); print(df.groupby("method").mean(numeric_only=True).drop(columns="seed").round(3).to_string())

REF = {"tuned GRU": lambda s: np.load(PRED / f"exp44_{DATA}_gru_plus_seq_s{s}.npz")["p"],
       "tuned GRU-D": lambda s: np.load(PRED / f"exp44_{DATA}_grud_seq_s{s}.npz")["p"],
       "AMA": lambda s: np.load(PRED / f"exp47_{DATA}_AMA_s{s}.npz")["p"] if (PRED / f"exp47_{DATA}_AMA_s{s}.npz").exists()
       else np.load(PRED / f"exp46_AMA_s{s}.npz")["p"]}
U = np.unique(unit); idx_u = {u: np.where(unit == u)[0] for u in U}; rng = np.random.default_rng(0)
samples = [np.concatenate([idx_u[u] for u in rng.choice(U, len(U))]) for _ in range(B)]
rows = []
for m in ["router_CHS", "router_CH"]:
    for ref, load in REF.items():
        D, obs = [], []
        for s in seeds:
            a = load(s); b = np.load(PRED / f"{EXP}_{DATA}_{m}_s{s}.npz")["p"]
            obs.append(average_precision_score(y, b) - average_precision_score(y, a))
            D.append([average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]) for i in samples])
        D = np.mean(D, 0); p = 2 * min((D <= 0).mean(), (D >= 0).mean())
        rows.append(dict(method=m, versus=ref, dPRAUC=round(np.mean(obs), 4), ci_lo=round(np.quantile(D, .025), 4),
                         ci_hi=round(np.quantile(D, .975), 4), p=round(max(p, 1 / B), 4),
                         better=f"{sum(o > 0 for o in obs)}/{len(obs)}"))
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv(RES / f"{EXP}_{DATA}_vs.csv", index=False)
