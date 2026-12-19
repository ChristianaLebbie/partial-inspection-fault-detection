"""exp51: MetroPT-3 router WITH a sequence expert (router_CHS), decided 18 Dec 2026 before any result was seen.

MetroPT-3 has one compressor, so exp50 could not train a GRU (it needs many sequences). Here the compressor's history
is cut into calendar days; each day is one sequence for the GRU (exp44 "gru_plus", fixed setting hidden 64, lr 3e-3).
The tabular experts keep the full history (past readings cross day boundaries); only the GRU restarts each day.
Protocol as exp24/exp50: forward in time, test blocks F2, F3, F4, latest 20% of normal training windows for the
threshold (1 and 5 false alarms per day), schedules 0-4. Inner out-of-fold scores: 4 folds grouped by DAY for all
experts. If a GRU validation split has no leak window, the GRU trains for a fixed 25 epochs (no early stopping).
All baselines (current, ev_gate, locf_ind, AMA, GRU alone, router_CH) come from this same run.
Out: results/exp51_metropt.csv
"""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from pfi.data import load_metropt
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.strong import build_strong
from pfi.evaluate import fit_predict, XGB
from pfi.grud import make_sequences, _sub
from pfi.runner import append, log, PRED

NJOBS = int(os.environ.get("NJOBS", 4)); torch.set_num_threads(NJOBS); PARAMS = dict(XGB, n_jobs=NJOBS); CFG = dict(hidden=64, lr=3e-3)
ds = load_metropt(); y = ds.y; n = len(y); GROUPS = list(ds.groups); start = ds.meta["start"]
day = start.dt.floor("1D").astype("int64").to_numpy(); static = ds.static.astype(float)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
INNER = os.environ.get("INNER", "day")          # "hour": sensitivity run, inner folds grouped by clock hour as in exp50
hour = start.dt.floor("1h").astype("int64").to_numpy(); GKEY = hour if INNER == "hour" else day
SUF = "" if INNER == "day" else "_hour"
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def fp(F, a, b, seed):
    if y[a].min() == y[a].max():
        return np.full(len(b), 0.25 + 0.5 * float(y[a][0]))
    return fit_predict(F.iloc[a], y[a], F.iloc[b], seed, PARAMS)[0]


# ---- sequence expert (copied from exp44)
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
    if y_va[s_va["valid"]].sum() == 0:
        epochs, patience = 25, 10 ** 9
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
        yv = y_va[s_va["valid"]].numpy(); sc = average_precision_score(yv, pv) if yv.sum() > 0 else float(ep)
        if sc > best + 1e-4:
            best, bad = sc, 0; state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state); net.eval(); return net



def seq_fit_predict(X, fit_idx, pred_idx, seed):
    if y[fit_idx].max() == 0:
        return np.full(len(pred_idx), 0.25)
    dfit = np.unique(day[fit_idx]); r = np.random.default_rng(seed)
    pos = np.unique(day[fit_idx][y[fit_idx] == 1]); neg = np.setdiff1d(dfit, pos)
    dval = np.concatenate([r.choice(neg, max(1, len(neg) // 5), replace=False), r.choice(pos, len(pos) // 5, replace=False) if len(pos) >= 2 else []]).astype(dfit.dtype)
    dtr = np.setdiff1d(dfit, dval)
    V = X.to_numpy(float)[fit_idx]; mu = np.nan_to_num(np.nanmean(V, 0)); sd = np.nan_to_num(np.nanstd(V, 0)); sd[sd == 0] = 1
    keep_fit = np.zeros(n, bool); keep_fit[fit_idx] = True

    def seq(days, mask):
        u = np.where(mask, day, -1)
        s, idx = make_sequences(X, static, u, ds.order, days, mu, sd); Y = np.zeros(tuple(s["valid"].shape))
        for b, i in enumerate(idx):
            Y[b, :len(i)] = y[i]
        return s, torch.tensor(Y, dtype=torch.float32), idx
    s_tr, y_tr, _ = seq(dtr, keep_fit); s_va, y_va, _ = seq(dval, keep_fit)
    net = train_seq(CFG, s_tr, y_tr, s_va, y_va, seed)
    keep_p = np.zeros(n, bool); keep_p[pred_idx] = True
    s_te, _, idx_te = seq(np.unique(day[pred_idx]), keep_p)
    with torch.no_grad():
        P = torch.sigmoid(net(s_te["x"], s_te["m"], s_te["delta"], s_te["xlast"], s_te["static"])).numpy()
    out = np.full(n, np.nan)
    for b, i in enumerate(idx_te):
        out[i] = P[b, :len(i)]
    return out[pred_idx]

# ---- router
def rX(Z, idx, sch):
    g = np.stack([(sch[idx] == k).astype(float) for k in GROUPS], 1)
    return np.column_stack([*Z] + [z[:, None] * g for z in Z] + [g])


def lr_fp(Ftr, ytr, Fte):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
    return LogisticRegression(C=0.5, max_iter=3000).fit((Ftr - mu) / sd, ytr).predict_proba((Fte - mu) / sd)[:, 1]





F_ = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ds.meta["failures"]]
mids = [F_[k][1] + (F_[k + 1][0] - F_[k][1]) / 2 for k in range(3)]
blocks = {"F2": (mids[0], mids[1], F_[1]), "F3": (mids[1], mids[2], F_[2]), "F4": (mids[2], start.max() + pd.Timedelta("1h"), F_[3])}
WIN = pd.Timedelta("10min"); rows = []
for seed in SEEDS:
    sch = np.asarray(random_mix(ds, 100 + seed)); X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    for ev, (a, b, (la, lb)) in blocks.items():
        t0 = time.time()
        tr = np.where(start < a)[0]; te = np.where((start >= a) & (start < b))[0]
        trn = tr[y[tr] == 0]; cut = start.iloc[trn].quantile(0.8)
        cal = trn[(start.iloc[trn] >= cut).to_numpy()]; fit = np.setdiff1d(tr, cal)
        cal_days = (start.iloc[cal].max() - start.iloc[cal].min() + WIN).total_seconds() / 86400
        te_days = (start.iloc[te].max() - start.iloc[te].min() + WIN).total_seconds() / 86400
        st = start.iloc[te].reset_index(drop=True); yt = y[te]
        leak = ((st + WIN > la) & (st <= lb)).to_numpy() & (yt == 1)
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(fit, y[fit], GKEY[fit]))
        ct = np.concatenate([cal, te]); pv, pt = {}, {}
        Fs = {"C": build_features("current", X, H, ds.static, fit), "H": build_strong("ev_gate", X, H, ds.static, y, fit),
              "L": build_features("locf_ind", X, H, ds.static, fit), "A": build_features("cur_last", X, H, ds.static, fit)}
        for name, F in Fs.items():
            pt[name] = fp(F, fit, ct, seed)
            if name in "CH":
                pv[name] = np.full(len(fit), np.nan)
                for i, j in inner:
                    pv[name][j] = fp(F, fit[i], fit[j], seed)
        pt["S"] = seq_fit_predict(X, fit, ct, seed); pv["S"] = np.full(len(fit), np.nan)
        for i, j in inner:
            pv["S"][j] = seq_fit_predict(X, fit[i], fit[j], seed)
        scores = {"current": pt["C"], "ev_gate": pt["H"], "locf_ind": pt["L"], "AMA": pt["A"], "GRU_days": pt["S"]}
        for m, keys in (("router_CH", "CH"), ("router_CHS", "CHS")):
            Rv = rX([logit(pv[c]) for c in keys], fit, sch); Rt = rX([logit(pt[c]) for c in keys], ct, sch)
            scores[m] = lr_fp(Rv, y[fit], Rt)
        for m, p_all in scores.items():
            pc, ptt = p_all[:len(cal)], p_all[len(cal):]
            np.savez_compressed(PRED / f"exp51_metropt{SUF}_{m}_{ev}_s{seed}.npz", p=ptt)
            for target in (1.0, 5.0):
                rate = min(1.0, target * cal_days / len(cal))
                thr = np.quantile(pc, 1 - rate, method="higher"); al = ptt > thr; hit = np.where(al & leak)[0]
                delay = ((st.iloc[hit[0]] + WIN - la).total_seconds() / 60) if len(hit) else np.nan
                rows.append(dict(event=ev, seed=seed, method=m, FA_target_per_day=target,
                                 PR_AUC=average_precision_score(yt, ptt), detected=int(len(hit) > 0),
                                 delay_min=max(delay, 0) if len(hit) else np.nan, FA_per_day=(al & (yt == 0)).sum() / te_days))
            r = rows[-2]; log(ev, seed, m, "PR-AUC", round(r["PR_AUC"], 3), "| detected", r["detected"], "| delay", r["delay_min"])
        log(ev, seed, f"{(time.time() - t0) / 60:.1f} min")
        append(rows, f"exp51_metropt{SUF}.csv")
log("done")
