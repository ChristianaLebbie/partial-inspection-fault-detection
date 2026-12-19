"""NEW METHOD, version 4 (exp49; copy of exp48 with cross-fitted training)

Version 3 (18 Dec 2026): inspection-aware routing over THREE experts.

Thesis findings behind it:
  * current readings are best for visible faults (Ch4);
  * the last earlier readings recover hidden faults, selected by evidence (Ch4-5, static evidence gate);
  * on slowly degrading machines the trajectory itself carries evidence, which a sequence model uses (Ch4, tuned
    GRU beats AMA on C-MAPSS), while on AI4I-PMDI (independent records) it does not;
  * which source to trust depends on what the inspection measured, known at inspection time.

  expert C : XGBoost, current readings (missing left missing) + static features
  expert H : XGBoost, current readings + evidence-gated last readings (Algorithm 1)
  expert S : tuned GRU (exp44 "gru_plus": LOCF values, mask, time since each sensor was read, static; the
             configuration chosen by exp44 for this seed and fold, i.e. chosen without test machines)
  router   : logistic regression on [zC, zH, zS, inspection-group one-hot, zC x group, zH x group, zS x group]

Training without test data: in each outer fold the training machines are split 80/20 by machine (as exp44). The
experts are fitted on the 80% part; the router is fitted on the experts' scores for the 20% part. The alarm threshold
comes from router scores on that 20% part, cross-fitted over 4 machine-grouped folds. Test machines are used only
for the final scores.
Also reported: router_CH (experts C and H only) to show what the sequence expert adds.

Run:  DATA=ai4i|fd001|fd002 SEEDS=0 python experiments/exp48_three_expert_router.py
Out:  results/exp48_<data>.csv, results/predictions/exp48_<data>_<method>_s<seed>.npz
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
else:
    ds = load_cmapss(DATA.upper()); static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
MULTI = DATA == "fd002"; y, unit = ds.y, ds.unit; n = len(y); GROUPS = list(ds.groups); S = list(ds.X.columns)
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
    cfgs = json.loads(str(np.load(PRED / f"exp44_{DATA}_gru_plus_seq_s{seed}.npz")["cfg"]))
    P = {m: np.full(n, np.nan) for m in ["router_CHS", "router_CH"]}; A = {m: np.zeros(n, bool) for m in P}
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
        for m, keys in (("router_CHS", "CHS"), ("router_CH", "CH")):
            Rv = rX([logit(pv[c]) for c in keys], tr, sch); Rt = rX([logit(pt[c]) for c in keys], te, sch)
            P[m][te] = lr_fp(Rv, y[tr], Rt)
            cv = np.full(len(tr), np.nan)                      # cross-fitted router scores -> threshold
            for a, b in inner:
                cv[b] = lr_fp(Rv[a], y[tr][a], Rv[b])
            thr = np.quantile(cv[y[tr] == 0], 1 - FA / 100, method="higher"); A[m][te] = P[m][te] > thr
        log(DATA, seed, "fold", k, f"{(time.time() - t0) / 60:.1f} min")
    for m in P:
        res = evaluate(P[m], A[m], sch)
        np.savez_compressed(PRED / f"exp49_{DATA}_{m}_s{seed}.npz", p=P[m], alarm=A[m])
        ALL.append(dict(data=DATA, seed=seed, method=m, **res)); log(DATA, seed, m, {k: round(float(v), 3) for k, v in res.items()})
    append(ALL, f"exp49_{DATA}{os.environ.get('TAG', '')}.csv")
log("done")
