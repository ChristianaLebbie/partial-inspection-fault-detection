"""Prof. Xu, point 4: hidden-fault recall split into partly hidden and fully hidden faults (AI4I-PMDI, scenario S1).

Uses the saved test predictions and the same alarm thresholds as the thesis (1 false alarm per 100 normal records,
chosen on inner out-of-fold predictions of the training units). Partly hidden: at least one causal sensor of the
labelled failure mode is measured at that inspection; fully hidden: none is.
Out: results/supervisor_nov/p4b_partly_fully_hidden.csv
"""
import numpy as np
import pandas as pd
from sv_common import ai4i, load_pred, alarms_at, SEEDS, OUT, CAUSAL
from pfi.schedules import ai4i_realistic, hidden_mask

ds = ai4i(); rows = []
for seed in SEEDS:
    sch = ai4i_realistic(ds, 100 + seed); hid = hidden_mask(ds, sch); mode = ds.meta["mode"]; groups = ds.groups
    part = np.array([h and any(s in groups[c] for s in CAUSAL[m]) for h, m, c in zip(hid, mode, sch)])
    full = hid & ~part
    for m, name in [("current", "Current readings only"), ("locf_ind", "LOCF with indicators"), ("cur_last", "AMA")]:
        pr, fold, inner = load_pred(f"ai4i_S1_{m}", seed)
        alarm, _ = alarms_at(pr, fold, inner, ds.y, 1.0)
        for grp, mask in [("all hidden", hid), ("partly hidden", part), ("fully hidden", full)]:
            pos = mask & (ds.y == 1)
            rows.append(dict(seed=seed, input=name, group=grp, n=int(pos.sum()), recall=float(alarm[pos].mean())))
r = pd.DataFrame(rows); r.to_csv(OUT / "p4b_partly_fully_hidden.csv", index=False)
print(r.groupby(["group", "input"]).agg(n=("n", "mean"), recall=("recall", "mean"), sd=("recall", "std")).round(4).to_string())
