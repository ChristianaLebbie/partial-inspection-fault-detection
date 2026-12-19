"""exp52 CONFIRMATORY RUN of the inspection-aware router (frozen 19 Dec 2026, see PREREGISTRATION_router.md).

One method for every dataset, fixed before any exp52 result was seen:
  experts  C = XGBoost on current readings; H = XGBoost with the static evidence gate (Algorithm 1);
           S = GRU ("gru_plus" of exp44): setting chosen by exp44 for this seed and fold where exp44 ran, otherwise the
               fixed setting hidden 128, lr 1e-3 (the setting exp44 chose most often on C-MAPSS, 20 of 30 folds).
  router   logistic regression on expert logits, inspection-group one-hot and logit x group (inspection-aware).
  SELECT   (the final method) in each outer fold, use the 3-expert router (CHS) or the 2-expert router (CH),
           whichever has the higher PR-AUC on the cross-fitted inner scores of the TRAINING machines only.
Ablations, same experts and folds: STACK (router without inspection-group terms), AVG (mean of expert logits),
IA_CHS, IA_CH. Expert scores are saved, so each expert is also a baseline.
Datasets: ai4i (schedules 0-9), fd001, fd002, fd003, fd004 (seeds 0-2; FD003/FD004 never used before = clean test),
scania (2,121-truck sample of exp21, seeds 0-2). Thresholds: 1 false alarm per 100 normal records, from the
cross-fitted inner scores. Out: results/exp52_<data>.csv, results/predictions/exp52_<data>_<method>_s<seed>.npz
"""
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GroupKFold
from pfi.data import load_ai4i, load_cmapss
from pfi.data_scania import load_scania
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import condition_normalise, _cols
from pfi.strong import kept_sensors
from pfi.evaluate import fit_predict, XGB
from pfi.grud import make_sequences, _sub
from pfi.runner import append, log, PRED

NJOBS = int(os.environ.get("NJOBS", 2)); torch.set_num_threads(NJOBS); DATA = os.environ.get("DATA", "ai4i")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4,5,6,7,8,9" if DATA == "ai4i" else "0,1,2").split(",")]
PARAMS = dict(XGB, n_jobs=NJOBS); FA = 1.0
CAUSAL = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}
if DATA == "ai4i":
    ds = load_ai4i(); static = ds.static.astype(float)
elif DATA == "scania":
    ds = load_scania(100_000, 24); static = ds.static.astype(float)
else:
    ds = load_cmapss(DATA.upper()); static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
MULTI = DATA in ("fd002", "fd004"); FIXED = dict(hidden=128, lr=1e-3); y, unit = ds.y, ds.unit; n = len(y); GROUPS = list(ds.groups); S = list(ds.X.columns)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


# ------------------------------------------------------------------ sequence expert (copied from exp44)
class GRUPlus(nn.Module):
    def __init__(self, d, d_static, hidden=64):
        super().__init__()
        self.gru = nn.GRU(3 * d + d_static, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 2 * d + d_static, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m, delta_, xlast, st):
        xh = m * x + (1 - m) * xlast
        h, _ = self.gru(torch.cat([xh, m, torch.log1p(delta_), st], 2))
        return self.head(torch.cat([h, xh, m, st], 2)).squeeze(2)


def train_seq(cfg, s_tr, y_tr, s_va, y_va, seed, epochs=120, patience=12, batch=8):
    torch.manual_seed(seed); np.random.seed(seed)
    net = GRUPlus(s_tr["x"].shape[2], s_tr["static"].shape[2], cfg["hidden"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    v = s_tr["valid"]; yy = y_tr[v]
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(20.0, float((yy == 0).sum() / max(1, (yy == 1).sum())))))
    args = lambda s: (s["x"], s["m"], s["delta"], s["xlast"], s["static"])
    best, state, bad = -1.0, None, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(v.shape[0])
        for k in range(0, len(perm), batch):
            i = perm[k:k + batch]; sb = _sub(s_tr, i); vb = sb["valid"]
            if vb.sum() == 0:
                continue
            opt.zero_grad(); loss = lossf(net(*args(sb))[vb], y_tr[i][vb]); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(*args(s_va)))[s_va["valid"]].numpy()
        yv = y_va[s_va["valid"]].numpy(); sc = average_precision_score(yv, pv) if yv.sum() > 0 else 0.0
        if sc > best + 1e-4:
            best, bad = sc, 0; state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state); net.eval(); return net


def seq_fit_predict(cfg, X, fit_idx, pred_idx, seed):
    ufit = np.unique(unit[fit_idx]); r = np.random.default_rng(seed)
    uval = r.choice(ufit, max(1, len(ufit) // 5), replace=False); utr = np.setdiff1d(ufit, uval)
    V = X.to_numpy(float)[fit_idx]; mu = np.nan_to_num(np.nanmean(V, 0)); sd = np.nan_to_num(np.nanstd(V, 0)); sd[sd == 0] = 1

    def seq(units):
        s, idx = make_sequences(X, static, unit, ds.order, units, mu, sd); Y = np.zeros(tuple(s["valid"].shape))
        for b, i in enumerate(idx):
            Y[b, :len(i)] = y[i]
        return s, torch.tensor(Y, dtype=torch.float32), idx
    s_tr, y_tr, _ = seq(utr); s_va, y_va, _ = seq(uval)
    net = train_seq(cfg, s_tr, y_tr, s_va, y_va, seed)
    s_te, _, idx_te = seq(np.unique(unit[pred_idx]))
    with torch.no_grad():
        P = torch.sigmoid(net(s_te["x"], s_te["m"], s_te["delta"], s_te["xlast"], s_te["static"])).numpy()
    out = np.full(n, np.nan)
    for b, i in enumerate(idx_te):
        out[i] = P[b, :len(i)]
    return out[pred_idx]


# ------------------------------------------------------------------ router
def rX(Z, idx, sch):
    g = np.stack([(sch[idx] == k).astype(float) for k in GROUPS], 1)
    return np.column_stack([*Z] + [z[:, None] * g for z in Z] + [g])


def lr_fp(Ftr, ytr, Fte):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
    return LogisticRegression(C=0.5, max_iter=3000).fit((Ftr - mu) / sd, ytr).predict_proba((Fte - mu) / sd)[:, 1]


def evaluate(p, alarm, sch):
    res = dict(PR_AUC=average_precision_score(y, p), recall_all=alarm[y == 1].mean(), FA_realised_per100=100 * alarm[y == 0].mean())
    if DATA == "ai4i":
        hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch); mode = ds.meta["mode"]
        fully = np.array([h and not (CAUSAL[m] & set(ds.groups[g])) for h, m, g in zip(hid, mode, sch)])
        res.update(recall_hidden=alarm[hid].mean(), recall_fully=alarm[fully].mean(), recall_visible=alarm[vis].mean())
    return res


ALL = []
for seed in SEEDS:
    t0 = time.time()
    sch = np.asarray(ai4i_realistic(ds, 100 + seed) if DATA == "ai4i" else random_mix(ds, 100 + seed))
    X0 = apply_schedule(ds.X, sch, ds.groups)
    f44 = PRED / f"exp44_{DATA}_gru_plus_seq_s{seed}.npz"
    cfgs = json.loads(str(np.load(f44)["cfg"])) if f44.exists() else [FIXED] * 5
    M = ["SELECT", "IA_CHS", "IA_CH", "STACK_CHS", "AVG_CHS", "expert_C", "expert_H", "expert_S"]
    P = {m: np.full(n, np.nan) for m in M}; A = {m: np.zeros(n, bool) for m in M}; chosen = []
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(np.zeros(n), y, unit)):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(tr, y[tr], unit[tr]))
        X = condition_normalise(X0, ds.static["cond"].to_numpy(), tr) if MULTI else X0
        H = past_features(X, unit, ds.order, stats=("last", "stale"))
        FC = pd.concat([X, static], axis=1)
        FH = pd.concat([X, _cols(H, "last", kept_sensors(X, H, y, tr)), static], axis=1)
        pv, pt = {}, {}                     # pv: inner out-of-fold scores of the training machines; pt: test scores
        for name, F in (("C", FC), ("H", FH)):
            pt[name] = fit_predict(F.iloc[tr], y[tr], F.iloc[te], seed, PARAMS)[0]
            pv[name] = np.full(len(tr), np.nan)
            for a, b in inner:
                pv[name][b] = fit_predict(F.iloc[tr[a]], y[tr[a]], F.iloc[tr[b]], seed, PARAMS)[0]
        pt["S"] = seq_fit_predict(cfgs[k], X, tr, te, seed); pv["S"] = np.full(len(tr), np.nan)
        for a, b in inner:
            pv["S"][b] = seq_fit_predict(cfgs[k], X, tr[a], tr[b], seed)
        CV = {}
        for m, keys, ia in (("IA_CHS", "CHS", True), ("IA_CH", "CH", True), ("STACK_CHS", "CHS", False)):
            Zv = [logit(pv[c]) for c in keys]; Zt = [logit(pt[c]) for c in keys]
            Rv = rX(Zv, tr, sch) if ia else np.column_stack(Zv); Rt = rX(Zt, te, sch) if ia else np.column_stack(Zt)
            P[m][te] = lr_fp(Rv, y[tr], Rt)
            cv = np.full(len(tr), np.nan)                      # cross-fitted router scores -> threshold and selection
            for a, b in inner:
                cv[b] = lr_fp(Rv[a], y[tr][a], Rv[b])
            CV[m] = cv; thr = np.quantile(cv[y[tr] == 0], 1 - FA / 100, method="higher"); A[m][te] = P[m][te] > thr
        avg_v = np.mean([logit(pv[c]) for c in "CHS"], 0); P["AVG_CHS"][te] = np.mean([logit(pt[c]) for c in "CHS"], 0)
        A["AVG_CHS"][te] = P["AVG_CHS"][te] > np.quantile(avg_v[y[tr] == 0], 1 - FA / 100, method="higher")
        for c in "CHS":
            P["expert_" + c][te] = pt[c]
            A["expert_" + c][te] = pt[c] > np.quantile(pv[c][y[tr] == 0], 1 - FA / 100, method="higher")
        pick = "IA_CHS" if average_precision_score(y[tr], CV["IA_CHS"]) >= average_precision_score(y[tr], CV["IA_CH"]) else "IA_CH"
        chosen.append(pick); P["SELECT"][te] = P[pick][te]; A["SELECT"][te] = A[pick][te]
        log(DATA, seed, "fold", k, f"{(time.time() - t0) / 60:.1f} min", "SELECT ->", pick)
    for m in P:
        res = evaluate(P[m], A[m], sch)
        np.savez_compressed(PRED / f"exp52_{DATA}_{m}_s{seed}.npz", p=P[m], alarm=A[m], chosen=np.array(chosen))
        ALL.append(dict(data=DATA, seed=seed, method=m, chosen="|".join(chosen) if m == "SELECT" else "", **res)); log(DATA, seed, m, {k: round(float(v), 3) for k, v in res.items()})
    append(ALL, f"exp52_{DATA}{os.environ.get('TAG', '')}.csv")
log("done")
