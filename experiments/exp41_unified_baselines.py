"""Prof. Xu's comments of 16 Dec 2026, requirement 1: strengthened baselines under ONE protocol (AI4I-PMDI).

Every input below is evaluated with the same
  * inspection schedule: realistic schedule S1, seeds 0-9 (schedule seed 100 + seed, as exp31),
  * cross-validation: 5-fold StratifiedGroupKFold grouped by machine (random_state = seed, as exp31),
  * threshold rule: for each outer fold, the threshold giving 1 false alarm per 100 normal records on the
    inner out-of-fold predictions of that fold's TRAINING machines (4-fold grouped inner CV; no test data),
  * measures: PR-AUC (all faults, hidden faults), recall of hidden / partly hidden / fully hidden / visible
    faults at that threshold, realised false-alarm rate. Intervals: exp41_summary.py (paired bootstrap over
    machines, pooled over seeds).

Inputs (tabular inputs use XGBoost with the thesis settings unless the name says LightGBM):
  xgb_native      current readings only, XGBoost's native missing-value handling
  lgbm_native     current readings only, LightGBM's native missing-value handling
  mean_ind        mean imputation (training statistics) + missing-value indicators
  median_ind      median imputation + missing-value indicators
  knn_ind         k-NN imputation (k = 5, standardised with training statistics) + missing-value indicators
  locf            last observation carried forward (no indicators)
  locf_ind        LOCF + missing-value indicators
  locf_ind_time   LOCF + indicators + temporal features (age of every sensor's last reading, in inspections,
                  and the change since the last reading for sensors measured now)
  AMA             current readings (missing left missing) + last earlier reading of every sensor
  AMA_lgbm        AMA with LightGBM
  r2_gate         reconstruction (R^2) gate, thesis Section 3 "reliability-gated last value"
  ev_gate         static evidence gate (Algorithm 1)
  complete        complete data (upper reference; not available in practice)
  simple_gru      a plain GRU over each machine's inspections: LOCF-filled values + mask + product type
  grud            GRU-D (thesis configuration: 64 hidden units, lr 0.005, batch 8)
Sequence models: early stopping on 20% of the fitting machines (validation machines, never test machines).

Run:  PART=tabular  python experiments/exp41_unified_baselines.py
      PART=sequence python experiments/exp41_unified_baselines.py
Out:  results/predictions/exp41_<input>_s<seed>.npz (predictions, alarms, inner predictions); per-run CSV
      results/exp41_unified_baselines_<PART><TAG>.csv. The reported table is made by exp41_summary.py from the
      saved predictions (results/exp41_summary.csv, results/exp41_vs_AMA.csv).
"""
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import KNNImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import build_features, _cols, _ind, locf_impute
from pfi.strong import build_strong, delta
from pfi.evaluate import fit_predict, XGB
from pfi.grud import GRUD, make_sequences, _sub
from pfi.runner import append, log, PRED

NJOBS = int(os.environ.get("NJOBS", 2)); torch.set_num_threads(NJOBS)
PART = os.environ.get("PART", "tabular")
SEEDS = [int(s) for s in os.environ.get("SEEDS", ",".join(map(str, range(10)))).split(",")]
ONLY = [m for m in os.environ.get("ONLY", "").split(",") if m]
PARAMS = dict(XGB, n_jobs=NJOBS)
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.9, subsample_freq=1,
           deterministic=True, force_row_wise=True, n_jobs=NJOBS, verbose=-1)
FA = 1.0                                         # false alarms per 100 normal records
CAUSAL = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}

ds = load_ai4i(); y, unit = ds.y, ds.unit; n = len(y); static = ds.static.astype(float)


# ------------------------------------------------------------------ fitters
def xgb_fit(Ftr, ytr, Fte, seed):
    return fit_predict(Ftr, ytr, Fte, seed, PARAMS)[0]


def lgbm_fit(Ftr, ytr, Fte, seed):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(**LGB, random_state=seed); m.fit(Ftr, ytr)
    return m.predict_proba(Fte)[:, 1]


def splits(seed):
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in outer.split(np.zeros(n), y, unit):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(tr, y[tr], unit[tr]))
        yield tr, te, inner


def cv_tabular(build, fitter, seed):
    """Same splits as pfi.evaluate.cv_predict (outer random_state = seed, inner = seed + 1)."""
    p = np.full(n, np.nan); fold = np.full(n, -1); inner_out = []
    for f, (tr, te, inner) in enumerate(splits(seed)):
        F = build(tr)
        p[te] = fitter(F.iloc[tr], y[tr], F.iloc[te], seed); fold[te] = f
        ip = np.full(len(tr), np.nan)
        for a, b in inner:
            ip[b] = fitter(F.iloc[tr[a]], y[tr[a]], F.iloc[tr[b]], seed)
        inner_out.append((tr, ip))
    return p, fold, inner_out


# ------------------------------------------------------------------ imputation baselines
def imputed_ind(X, kind):
    def build(tr):
        V = X.to_numpy(float); Vt = V[tr]
        if kind == "mean":
            fill = np.nanmean(Vt, 0); out = np.where(np.isnan(V), fill, V)
        elif kind == "median":
            fill = np.nanmedian(Vt, 0); out = np.where(np.isnan(V), fill, V)
        else:  # k-NN on standardised values, neighbours from training records only
            mu, sd = np.nanmean(Vt, 0), np.nanstd(Vt, 0); sd[sd == 0] = 1
            imp = KNNImputer(n_neighbors=5).fit((Vt - mu) / sd)
            out = imp.transform((V - mu) / sd) * sd + mu
        F = pd.DataFrame(out, columns=[f"imp_{c}" for c in X.columns], index=X.index)
        return pd.concat([F, _ind(X), static], axis=1)
    return build


def locf_ind_time(X, H):
    s = list(X.columns)
    return lambda tr: pd.concat([locf_impute(X, H, "last"), _ind(X), _cols(H, "stale", s), delta(X, H), static], axis=1)


# ------------------------------------------------------------------ sequence baselines
class SimpleGRU(nn.Module):
    """Plain GRU: at each inspection it reads the LOCF-filled standardised values, the mask and the product type."""
    def __init__(self, d, d_static, hidden=64):
        super().__init__()
        self.gru = nn.GRU(2 * d + d_static, hidden, batch_first=True)
        self.out = nn.Linear(hidden + d_static, 1)

    def forward(self, x, m, delta_, xlast, st):
        xh = m * x + (1 - m) * xlast                       # last observed value (0 = training mean if none)
        h, _ = self.gru(torch.cat([xh, m, st], 2))
        return self.out(torch.cat([h, st], 2)).squeeze(2)


def fit_seq(net_cls, seq_tr, y_tr, seq_val, y_val, seq_te, seed, epochs=150, patience=15, lr=5e-3, hidden=64, batch=8):
    torch.manual_seed(seed); np.random.seed(seed)
    d = seq_tr["x"].shape[2]; dst = seq_tr["static"].shape[2]
    net = net_cls(d, dst, hidden); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    v = seq_tr["valid"]; yy = y_tr[v]
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(20.0, float((yy == 0).sum() / max(1, (yy == 1).sum())))))
    args = lambda s: (s["x"], s["m"], s["delta"], s["xlast"], s["static"])
    best, state, bad = -1.0, None, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(v.shape[0])
        for k in range(0, len(perm), batch):
            i = perm[k:k + batch]; sb = _sub(seq_tr, i); vb = sb["valid"]
            if vb.sum() == 0:
                continue
            opt.zero_grad(); loss = lossf(net(*args(sb))[vb], y_tr[i][vb]); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(*args(seq_val)))[seq_val["valid"]].numpy()
        yv = y_val[seq_val["valid"]].numpy(); score = average_precision_score(yv, pv) if yv.sum() > 0 else 0.0
        if score > best + 1e-4:
            best, bad = score, 0; state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(*args(seq_te))).numpy()


def seq_predict(net_cls, X, fit_idx, pred_idx, seed):
    """Fit on the machines of fit_idx (20% of them held out for early stopping), predict records pred_idx."""
    ufit = np.unique(unit[fit_idx]); r = np.random.default_rng(seed)
    uval = r.choice(ufit, max(1, len(ufit) // 5), replace=False); utr = np.setdiff1d(ufit, uval)
    V = X.to_numpy(float)[fit_idx]; mu = np.nanmean(V, 0); sd = np.nanstd(V, 0); sd[sd == 0] = 1

    def seq(units):
        s, idx = make_sequences(X, static, unit, ds.order, units, mu, sd); Y = np.zeros(tuple(s["valid"].shape))
        for b, i in enumerate(idx):
            Y[b, :len(i)] = y[i]
        return s, torch.tensor(Y, dtype=torch.float32), idx
    s_tr, y_tr, _ = seq(utr); s_va, y_va, _ = seq(uval); s_te, _, idx_te = seq(np.unique(unit[pred_idx]))
    P = fit_seq(net_cls, s_tr, y_tr, s_va, y_va, s_te, seed)
    out = np.full(n, np.nan)
    for b, i in enumerate(idx_te):
        out[i] = P[b, :len(i)]
    return out[pred_idx]


def cv_sequence(net_cls, X, seed):
    p = np.full(n, np.nan); fold = np.full(n, -1); inner_out = []
    for f, (tr, te, inner) in enumerate(splits(seed)):
        p[te] = seq_predict(net_cls, X, tr, te, seed); fold[te] = f
        ip = np.full(len(tr), np.nan)
        for a, b in inner:
            ip[b] = seq_predict(net_cls, X, tr[a], tr[b], seed)
        inner_out.append((tr, ip))
    return p, fold, inner_out


# ------------------------------------------------------------------ evaluation
def evaluate(p, fold, inner_out, sch):
    hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch); mode = ds.meta["mode"]
    fully = np.array([h and not (CAUSAL[m] & set(ds.groups[g])) for h, m, g in zip(hid, mode, sch)])
    partly = hid & ~fully; normal = y == 0
    alarm = np.zeros(n, bool)
    for k, (tr, ip) in enumerate(inner_out):
        thr = np.quantile(ip[y[tr] == 0], 1 - FA / 100, method="higher"); alarm[fold == k] = p[fold == k] > thr
    keep_h = hid | normal
    return dict(PR_AUC=average_precision_score(y, p), PR_AUC_hidden=average_precision_score(y[keep_h], p[keep_h]),
                recall_all=alarm[y == 1].mean(), recall_hidden=alarm[hid].mean(), recall_partly=alarm[partly].mean(),
                recall_fully=alarm[fully].mean(), recall_visible=alarm[vis].mean(),
                FA_realised_per100=100 * alarm[normal].mean(), n_hidden=int(hid.sum()), n_fully=int(fully.sum()),
                n_visible=int(vis.sum())), alarm


ALL = []
for seed in SEEDS:
    sch = ai4i_realistic(ds, 100 + seed); X = apply_schedule(ds.X, sch, ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    if PART == "tabular":
        jobs = {
            "xgb_native": (lambda tr: build_features("current", X, H, ds.static, tr), xgb_fit),
            "lgbm_native": (lambda tr: build_features("current", X, H, ds.static, tr), lgbm_fit),
            "mean_ind": (imputed_ind(X, "mean"), xgb_fit),
            "median_ind": (imputed_ind(X, "median"), xgb_fit),
            "knn_ind": (imputed_ind(X, "knn"), xgb_fit),
            "locf": (lambda tr: build_features("locf", X, H, ds.static, tr), xgb_fit),
            "locf_ind": (lambda tr: build_features("locf_ind", X, H, ds.static, tr), xgb_fit),
            "locf_ind_time": (locf_ind_time(X, H), xgb_fit),
            "AMA": (lambda tr: build_features("cur_last", X, H, ds.static, tr), xgb_fit),
            "AMA_lgbm": (lambda tr: build_features("cur_last", X, H, ds.static, tr), lgbm_fit),
            "r2_gate": (lambda tr: build_features("gated", X, H, ds.static, tr), xgb_fit),
            "ev_gate": (lambda tr: build_strong("ev_gate", X, H, ds.static, ds.y, tr), xgb_fit),
            "complete": (lambda tr: build_features("current", ds.X, H, ds.static, tr), xgb_fit),
        }
        run = {m: (lambda b=b, f=f: cv_tabular(b, f, seed)) for m, (b, f) in jobs.items()}
    else:
        run = {"simple_gru": lambda: cv_sequence(SimpleGRU, X, seed), "grud": lambda: cv_sequence(GRUD, X, seed)}
    for m, job in run.items():
        if ONLY and m not in ONLY:
            continue
        t0 = time.time(); p, fold, inner_out = job()
        res, alarm = evaluate(p, fold, inner_out, sch)
        np.savez_compressed(PRED / f"exp41_{m}_s{seed}.npz", p=p, fold=fold, alarm=alarm,
                            **{f"inner{k}_idx": tr for k, (tr, _) in enumerate(inner_out)},
                            **{f"inner{k}_p": ip for k, (_, ip) in enumerate(inner_out)})
        ALL.append(dict(seed=seed, input=m, seconds=round(time.time() - t0, 1), **res))
        log(seed, m, {k: round(float(v), 3) for k, v in res.items() if k.startswith(("PR", "recall"))})
        append(ALL, f"exp41_unified_baselines_{PART}{os.environ.get('TAG', '')}.csv")
log("done")
