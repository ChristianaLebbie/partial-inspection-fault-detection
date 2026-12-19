"""NEW METHOD, version 4 on the REAL datasets (exp50): the cross-fitted inspection-aware router of exp49.

SCANIA Component X (DATA=scania): the 2,121-truck sample of exp21 (about 100,000 readouts), random_mix schedules
  (seeds 0-2), the same 5 outer folds grouped by truck as exp21 (cv_predict), so router scores are paired with the
  exp21 predictions. Experts: C = XGBoost on current readings, H = XGBoost with the evidence gate, S = GRU (exp44
  "gru_plus"). SCANIA has no exp44 tuning, so S uses ONE fixed setting (hidden 64, lr 3e-3, the first exp44 grid
  point) for every fold; it is not tuned. The router and its threshold are cross-fitted exactly as in exp49.
  Expert test scores are saved too (exp50_scania_expert_<C|H|S>_s<seed>.npz), so each expert is also a baseline.

MetroPT-3 (DATA=metropt): one compressor, so the protocol of exp24 (thesis Table 4.16): forward in time, one test
  block per leak (F2, F3, F4), the latest 20% of normal training windows held out to set the threshold for 1 and
  5 false alarms per day, schedules seeds 0-4. Only experts C and H (router_CH): a sequence expert needs many
  machines to train and validate on, and MetroPT-3 has one. Inner out-of-fold scores on the fitting windows come
  from 4 folds grouped by clock hour (windows of one hour stay together). Test windows are never used for fitting.

Run:  DATA=scania|metropt NJOBS=4 python experiments/exp50_real_router.py
Out:  results/exp50_<data>.csv, results/predictions/exp50_<data>_*.npz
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
from sklearn.model_selection import StratifiedGroupKFold
from pfi.data import load_metropt
from pfi.data_scania import load_scania
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong
from pfi.evaluate import fit_predict, XGB
from pfi.grud import make_sequences, _sub
from pfi.runner import append, log, PRED

NJOBS = int(os.environ.get("NJOBS", 4)); torch.set_num_threads(NJOBS); DATA = os.environ.get("DATA", "scania")
PARAMS = dict(XGB, n_jobs=NJOBS); FA = 1.0; CFG = dict(hidden=64, lr=3e-3)
if DATA == "scania":
    FULL = os.environ.get("FULL", "0") == "1"      # full fleet (23,550 trucks, as exp22): experts C and H only
    ds = load_scania(10_000_000 if FULL else 100_000, 24); SEEDS = [0, 1, 2]
else:
    ds = load_metropt(); SEEDS = [0, 1, 2, 3, 4]
SEEDS = [int(s) for s in os.environ.get("SEEDS", ",".join(map(str, SEEDS))).split(",")]
static = ds.static.astype(float)
y, unit = ds.y, ds.unit; n = len(y); GROUPS = list(ds.groups)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def fp(F, a, b, seed):
    """XGBoost fit on rows a, scores for rows b; constant score if the fitting rows have one class only."""
    if y[a].min() == y[a].max():
        return np.full(len(b), float(y[a][0]) * 0.5 + 0.25)
    return fit_predict(F.iloc[a], y[a], F.iloc[b], seed, PARAMS)[0]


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


def train_seq(cfg, s_tr, y_tr, s_va, y_va, seed, epochs=60, patience=8, batch=16):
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




def scania():
    ALL = []
    for seed in SEEDS:
        t0 = time.time(); sch = np.asarray(random_mix(ds, 100 + seed))
        X = apply_schedule(ds.X, sch, ds.groups); H = past_features(X, unit, ds.order, stats=("last", "stale")).astype("float32")
        P = {m: np.full(n, np.nan) for m in ["router_CHS", "router_CH", "expert_C", "expert_H", "expert_S"]}
        A = {m: np.zeros(n, bool) for m in ["router_CHS", "router_CH"]}
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(outer.split(np.zeros(n), y, unit)):
            inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(tr, y[tr], unit[tr]))
            pv, pt = {}, {}
            for name in "CH":                       # one feature table at a time (memory)
                F = build_features("current", X, H, static, tr) if name == "C" else build_strong("ev_gate", X, H, static, y, tr)
                pt[name] = fp(F, tr, te, seed); pv[name] = np.full(len(tr), np.nan)
                for a, b in inner:
                    pv[name][b] = fp(F, tr[a], tr[b], seed)
                del F
            if not FULL:
                pt["S"] = seq_fit_predict(CFG, X, tr, te, seed); pv["S"] = np.full(len(tr), np.nan)
                for a, b in inner:
                    pv["S"][b] = seq_fit_predict(CFG, X, tr[a], tr[b], seed)
            for c in pt:
                P["expert_" + c][te] = pt[c]
            for m, keys in ((("router_CH", "CH"),) if FULL else (("router_CHS", "CHS"), ("router_CH", "CH"))):
                Rv = rX([logit(pv[c]) for c in keys], tr, sch); Rt = rX([logit(pt[c]) for c in keys], te, sch)
                P[m][te] = lr_fp(Rv, y[tr], Rt); cv = np.full(len(tr), np.nan)
                for a, b in inner:
                    cv[b] = lr_fp(Rv[a], y[tr][a], Rv[b])
                thr = np.quantile(cv[y[tr] == 0], 1 - FA / 100, method="higher"); A[m][te] = P[m][te] > thr
            log(DATA, seed, "fold", k, f"{(time.time() - t0) / 60:.1f} min")
        for m in [m for m in P if not np.isnan(P[m]).all()]:
            np.savez_compressed(PRED / f"exp50_{DATA}{'_full' if FULL else ''}_{m}_s{seed}.npz", p=P[m], alarm=A.get(m, np.zeros(n, bool)))
            res = dict(PR_AUC=average_precision_score(y, P[m]))
            if m in A:
                res.update(recall_all=A[m][y == 1].mean(), FA_realised_per100=100 * A[m][y == 0].mean())
            ALL.append(dict(data=DATA, seed=seed, method=m, **res)); log(DATA, seed, m, {k: round(float(v), 4) for k, v in res.items()})
        append(ALL, f"exp50_{DATA}{'_full' if FULL else ''}{os.environ.get('TAG', '')}.csv")


def metropt():
    start = ds.meta["start"]; F_ = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ds.meta["failures"]]
    mids = [F_[k][1] + (F_[k + 1][0] - F_[k][1]) / 2 for k in range(3)]
    blocks = {"F2": (mids[0], mids[1], F_[1]), "F3": (mids[1], mids[2], F_[2]), "F4": (mids[2], start.max() + pd.Timedelta("1h"), F_[3])}
    WIN = pd.Timedelta("10min"); hour = start.dt.floor("1h").astype("int64").to_numpy(); rows = []
    for seed in SEEDS:
        sch = np.asarray(random_mix(ds, 100 + seed)); X = apply_schedule(ds.X, sch, ds.groups)
        H = past_features(X, unit, ds.order, stats=("last", "stale"))
        for ev, (a, b, (la, lb)) in blocks.items():
            tr = np.where(start < a)[0]; te = np.where((start >= a) & (start < b))[0]
            trn = tr[y[tr] == 0]; cut = start.iloc[trn].quantile(0.8)
            cal = trn[(start.iloc[trn] >= cut).to_numpy()]; fit = np.setdiff1d(tr, cal)
            cal_days = (start.iloc[cal].max() - start.iloc[cal].min() + WIN).total_seconds() / 86400
            te_days = (start.iloc[te].max() - start.iloc[te].min() + WIN).total_seconds() / 86400
            st = start.iloc[te].reset_index(drop=True); yt = y[te]
            leak = ((st + WIN > la) & (st <= lb)).to_numpy() & (yt == 1)
            inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(fit, y[fit], hour[fit]))
            ct = np.concatenate([cal, te]); pv, pt = {}, {}
            Fs = {"C": build_features("current", X, H, ds.static, fit), "H": build_strong("ev_gate", X, H, ds.static, y, fit),
                  "L": build_features("locf_ind", X, H, ds.static, fit), "A": build_features("cur_last", X, H, ds.static, fit)}
            for name, F in Fs.items():
                pt[name] = fp(F, fit, ct, seed); pv[name] = np.full(len(fit), np.nan)
                for i, j in inner:
                    pv[name][j] = fp(F, fit[i], fit[j], seed)
            scores = {"current": pt["C"], "ev_gate": pt["H"], "locf_ind": pt["L"], "AMA": pt["A"]}
            for m, keys in (("router_CH", "CH"), ("router_CHL", "CHL")):      # CHL: version 5, adds LOCF + indicators
                Rv = rX([logit(pv[c]) for c in keys], fit, sch); Rt = rX([logit(pt[c]) for c in keys], ct, sch)
                scores[m] = lr_fp(Rv, y[fit], Rt)
            for m, p_all in scores.items():
                pc, ptt = p_all[:len(cal)], p_all[len(cal):]
                np.savez_compressed(PRED / f"exp50_metropt{os.environ.get('TAG', '')}_{m}_{ev}_s{seed}.npz", p=ptt)
                for target in (1.0, 5.0):
                    rate = min(1.0, target * cal_days / len(cal))
                    thr = np.quantile(pc, 1 - rate, method="higher"); al = ptt > thr; hit = np.where(al & leak)[0]
                    delay = ((st.iloc[hit[0]] + WIN - la).total_seconds() / 60) if len(hit) else np.nan
                    rows.append(dict(event=ev, seed=seed, method=m, FA_target_per_day=target,
                                     PR_AUC=average_precision_score(yt, ptt), detected=int(len(hit) > 0),
                                     delay_min=max(delay, 0) if len(hit) else np.nan, FA_per_day=(al & (yt == 0)).sum() / te_days))
                r = rows[-2]; log(ev, seed, m, "PR-AUC", round(r["PR_AUC"], 3), "| detected", r["detected"],
                                  "| delay", r["delay_min"], "| FA/day", round(r["FA_per_day"], 2))
            append(rows, f"exp50_metropt{os.environ.get('TAG', '')}.csv")


scania() if DATA == "scania" else metropt()
log("done")
