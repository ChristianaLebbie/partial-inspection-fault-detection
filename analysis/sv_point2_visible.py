"""Prof. Xu, point 2: why does visible-fault recall drop when history is added (AI4I-PMDI, scenario S1)?

Uses only the saved test predictions (no retraining). Scale-free comparisons, because the two models' scores are
not on the same scale:
  1. Low-false-alarm ROC of visible faults against normal records (TPR at FPR 0.5%, 1%, 2%, 5%), per outer fold
     and averaged.
  2. Where a visible fault's score falls among the normal records of the same fold (its percentile).
  3. What raises the bar: the share of the highest-scoring normal records (top 1% of each fold) that come right
     after a fault on the same machine (previous inspection was a fault), for each model.
  4. Counterfactual: the thesis threshold (1 false alarm per 100 normal training records, inner out-of-fold scores)
     recomputed after leaving out the normal training records that directly follow a fault.
Out: results/supervisor_nov/p2b_visible_loss.csv (+ printed summary)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sv_common import ai4i, load_pred, SEEDS, OUT
from pfi.schedules import ai4i_realistic, visible_mask

ds = ai4i(); y = ds.y
# normal records whose previous inspection on the same machine was a fault
order = np.lexsort((np.arange(len(y)), ds.order, ds.unit))
post = np.zeros(len(y), bool)
for a, b in zip(order[:-1], order[1:]):
    if ds.unit[a] == ds.unit[b] and y[a] == 1 and y[b] == 0:
        post[b] = True
print(f"normal records directly after a fault: {post.sum()} of {(y == 0).sum()} ({100 * post.mean() / (y == 0).mean():.2f}% of normals)")

rows = []
for seed in SEEDS:
    vis = visible_mask(ds, ai4i_realistic(ds, 100 + seed))
    for m, name in [("current", "Current readings only"), ("cur_last", "AMA")]:
        p, fold, inner = load_pred(f"ai4i_S1_{m}", seed)
        tpr = {f: [] for f in (0.005, 0.01, 0.02, 0.05)}; pct = []; top_post = []; rec, rec_cf, fa_cf = [], [], []
        for k, (idx, ip) in enumerate(inner):
            te = fold == k; nte = te & (y == 0); vte = te & (y == 1) & vis
            fpr, tp, _ = roc_curve(np.r_[np.zeros(nte.sum()), np.ones(vte.sum())], np.r_[p[nte], p[vte]])
            for f in tpr:
                tpr[f].append(np.interp(f, fpr, tp))
            nsc = np.sort(p[nte]); pct += list(np.searchsorted(nsc, p[vte]) / len(nsc))
            top = nte & (p >= np.quantile(p[nte], 0.99)); top_post.append(post[top].mean())
            norm_tr = y[idx] == 0
            t = np.quantile(ip[norm_tr], 0.99, method="higher")
            t_cf = np.quantile(ip[norm_tr & ~post[idx]], 0.99, method="higher")
            rec.append((p[vte] > t).mean()); rec_cf.append((p[vte] > t_cf).mean()); fa_cf.append(100 * (p[nte] > t_cf).mean())
        rows.append(dict(seed=seed, model=name, **{f"TPR@FPR{f:.3f}": np.mean(v) for f, v in tpr.items()},
                         visible_median_normal_percentile=float(np.median(pct)),
                         visible_share_above_normal_p99=float(np.mean(np.array(pct) > 0.99)),
                         top1pct_normals_after_fault=float(np.mean(top_post)),
                         visible_recall_thesis_threshold=float(np.mean(rec)),
                         visible_recall_threshold_without_postfault=float(np.mean(rec_cf)),
                         FA_per100_threshold_without_postfault=float(np.mean(fa_cf))))
r = pd.DataFrame(rows); r.to_csv(OUT / "p2b_visible_loss.csv", index=False)
pd.set_option("display.width", 250)
print(r.drop(columns="seed").groupby("model").mean().round(4).T.to_string())
