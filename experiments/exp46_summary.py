"""Summary of the exp46 pilot: mean over schedules and paired bootstrap over machines against AMA
(pooled over seeds, 2,000 resamples; same procedure as exp41_summary)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, hidden_mask, visible_mask
from pfi.runner import RES, PRED

ds = load_ai4i(); y, unit = ds.y, ds.unit
df = pd.read_csv(RES / "exp46_pilot_router.csv"); seeds = sorted(df.seed.unique())
cols = ["PR_AUC", "PR_AUC_hidden", "recall_hidden", "recall_fully", "recall_visible", "recall_all", "FA_realised_per100"]
print(f"seeds: {len(seeds)}\n", df.groupby("input")[cols].mean().round(3).sort_values("PR_AUC", ascending=False).to_string())

L = lambda m, s: np.load(PRED / f"exp46_{m}_s{s}.npz")
U = np.unique(unit); rng = np.random.default_rng(0); B = 2000
idx_u = {u: np.where(unit == u)[0] for u in U}
rows = []
for m in [x for x in df.input.unique() if x != "AMA"]:
    diffs = []; vis_d = []; hid_d = []
    samples = [rng.choice(U, len(U)) for _ in range(B)]
    for s in seeds:
        a, b = L("AMA", s), L(m, s); sch = ai4i_realistic(ds, 100 + s)
        hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch)
        d = []
        for smp in samples:
            ii = np.concatenate([idx_u[u] for u in smp])
            d.append(average_precision_score(y[ii], b["p"][ii]) - average_precision_score(y[ii], a["p"][ii]))
        diffs.append(d)
        vis_d.append(b["alarm"][vis].mean() - a["alarm"][vis].mean()); hid_d.append(b["alarm"][hid].mean() - a["alarm"][hid].mean())
    D = np.mean(diffs, 0)
    obs = df[df.input == m].PR_AUC.mean() - df[df.input == "AMA"].PR_AUC.mean()
    better = int((df[df.input == m].set_index("seed").PR_AUC > df[df.input == "AMA"].set_index("seed").PR_AUC).sum())
    p = 2 * min((D <= 0).mean(), (D >= 0).mean())
    rows.append(dict(input=m, dPRAUC=round(obs, 4), ci_lo=round(np.quantile(D, .025), 4), ci_hi=round(np.quantile(D, .975), 4),
                     p_boot=round(max(p, 1 / B), 4), better_schedules=f"{better}/{len(seeds)}",
                     d_visible_pts=round(100 * np.mean(vis_d), 1), d_hidden_pts=round(100 * np.mean(hid_d), 1)))
out = pd.DataFrame(rows); print("\nversus AMA:\n", out.to_string(index=False)); out.to_csv(RES / "exp46_vs_AMA.csv", index=False)
