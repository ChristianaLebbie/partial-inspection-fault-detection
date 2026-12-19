"""exp53 stage 2: combiners fitted on the cached expert scores and evidence descriptors (exp53_evidence_stacking.py).

Variants (fixed before any exp53 result was seen):
  EAS_CHS   logistic regression on expert logits Z (C, H, S), evidence descriptor e (3) and every Z x e product
  EAS_CH    same without the GRU expert
  STACK_CHS logistic regression on Z only (plain stacking; the strongest exp52 ablation)
  IA_CHS    exp52 inspection-aware router (Z, inspection-group one-hot, Z x group)
  AVG_CHS   mean of expert logits;  expert_C / expert_H / expert_S
All combiners: C = 0.5, standardised inputs, threshold = 1 false alarm per 100 normal records from the cross-fitted
inner scores of the training machines. Paired bootstrap over machines pooled over seeds (B = 1000) of EAS_CHS
against every other variant.
Run: DATA=ai4i SEEDS=0,1,2,3,4 python experiments/exp53_combine.py     (TAG= suffix for output names)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from pfi.data import load_ai4i, load_cmapss
from pfi.data_scania import load_scania
from pfi.schedules import hidden_mask, visible_mask
from pfi.runner import RES, PRED

DATA = os.environ.get("DATA", "ai4i"); TAG = os.environ.get("TAG", ""); B = int(os.environ.get("B", 1000))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]; FA = 1.0
ds = load_ai4i() if DATA == "ai4i" else load_scania(100_000, 24) if DATA == "scania" else load_cmapss(DATA.upper())
y, unit = ds.y, ds.unit; n = len(y); GROUPS = list(ds.groups)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def lr_fp(Ftr, ytr, Fte):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
    return LogisticRegression(C=0.5, max_iter=3000).fit((Ftr - mu) / sd, ytr).predict_proba((Fte - mu) / sd)[:, 1]


def design(kind, Z, E, sch_idx):
    Z = np.column_stack(Z)
    if kind == "STACK":
        return Z
    if kind == "IA":
        g = np.stack([(sch_idx == k).astype(float) for k in GROUPS], 1)
        return np.column_stack([Z, *(Z[:, [i]] * g for i in range(Z.shape[1])), g])
    return np.column_stack([Z, E, *(Z[:, [i]] * E for i in range(Z.shape[1]))])          # EAS


VARIANTS = {"EAS_CHS": ("EAS", "CHS"), "EAS_CH": ("EAS", "CH"), "STACK_CHS": ("STACK", "CHS"), "IA_CHS": ("IA", "CHS")}
rows, PRE = [], {}
for seed in SEEDS:
    M = list(VARIANTS) + ["AVG_CHS", "expert_C", "expert_H", "expert_S"]
    P = {m: np.full(n, np.nan) for m in M}; A = {m: np.zeros(n, bool) for m in M}
    for k in range(5):
        c = np.load(RES / "cache" / f"exp53_{DATA}_s{seed}_f{k}.npz", allow_pickle=True); tr, te, sch, inner = c["tr"], c["te"], c["sch"], c["inner"]
        pv = {e: c[f"pv_{e}"] for e in "CHS"}; pt = {e: c[f"pt_{e}"] for e in "CHS"}
        thr = lambda cv: np.quantile(cv[y[tr] == 0], 1 - FA / 100, method="higher")
        for m, (kind, keys) in VARIANTS.items():
            Rv = design(kind, [logit(pv[e]) for e in keys], c["Etr"], sch[tr]); Rt = design(kind, [logit(pt[e]) for e in keys], c["Ete"], sch[te])
            P[m][te] = lr_fp(Rv, y[tr], Rt); cv = np.full(len(tr), np.nan)
            for q in range(inner.max() + 1):
                b = inner == q; cv[b] = lr_fp(Rv[~b], y[tr][~b], Rv[b])
            A[m][te] = P[m][te] > thr(cv)
        av = np.mean([logit(pv[e]) for e in "CHS"], 0); P["AVG_CHS"][te] = np.mean([logit(pt[e]) for e in "CHS"], 0)
        A["AVG_CHS"][te] = P["AVG_CHS"][te] > thr(av)
        for e in "CHS":
            P["expert_" + e][te] = pt[e]; A["expert_" + e][te] = pt[e] > thr(pv[e])
    for m in M:
        r = dict(data=DATA, seed=seed, method=m, PR_AUC=ap(y, P[m]), recall_all=A[m][y == 1].mean(), FA_per100=100 * A[m][y == 0].mean())
        if DATA == "ai4i":
            hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch); r.update(recall_hidden=A[m][hid].mean(), recall_visible=A[m][vis].mean())
        rows.append(r); PRE[m, seed] = P[m]
        np.savez_compressed(PRED / f"exp53{TAG}_{DATA}_{m}_s{seed}.npz", p=P[m], alarm=A[m])
T = pd.DataFrame(rows); T.to_csv(RES / f"exp53{TAG}_{DATA}.csv", index=False)
print(T.groupby("method").mean(numeric_only=True).drop(columns="seed").round(4).sort_values("PR_AUC", ascending=False).to_string())

U = np.unique(unit); iu = {u: np.where(unit == u)[0] for u in U}; rng = np.random.default_rng(0)
Sb = [np.concatenate([iu[u] for u in rng.choice(U, len(U))]) for _ in range(B)]
out = []
for v in [m for m in T.method.unique() if m != "EAS_CHS"]:
    obs = [ap(y, PRE["EAS_CHS", s]) - ap(y, PRE[v, s]) for s in SEEDS]
    D = np.mean([[ap(y[i], PRE["EAS_CHS", s][i]) - ap(y[i], PRE[v, s][i]) for i in Sb] for s in SEEDS], 0)
    p = max(2 * min((D <= 0).mean(), (D >= 0).mean()), 1 / B)
    out.append(dict(method="EAS_CHS", versus=v, diff=round(np.mean(obs), 4), ci_lo=round(np.quantile(D, .025), 4),
                    ci_hi=round(np.quantile(D, .975), 4), p=p, better=f"{sum(o > 0 for o in obs)}/{len(SEEDS)}"))
O = pd.DataFrame(out); O.to_csv(RES / f"exp53{TAG}_{DATA}_tests.csv", index=False); print(O.to_string(index=False))
