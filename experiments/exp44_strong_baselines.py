"""Prof. Xu's comments of 16 Dec 2026, requirement 1 (second round): STRONG baselines under ONE protocol.

exp41 compared the requested baselines with one fixed XGBoost setting, on AI4I-PMDI only. Here every baseline is
made as strong as the protocol allows, and the comparison is repeated on all three datasets:

  * every input is tried with SEVEN classifiers: XGBoost and LightGBM (native missing-value handling, each tuned:
    the thesis setting plus N_CFG random settings), and the five classifiers of the thesis's classifier comparison
    (logistic regression, random forest, histogram gradient boosting, MLP; plus XGBoost above);
  * the hyperparameters and the classifier are chosen by grouped 4-fold inner cross-validation on the training
    machines of each outer fold (the same inner folds that give the alarm threshold), never on test machines;
    AMA gets exactly the same budget;
  * "best" = the classifier/setting with the highest inner-CV PR-AUC, i.e. the strongest version of each input
    that could be chosen without test data. Results are also saved for every classifier family separately.
  * sequence models (PART=seq): a tuned simple GRU whose output layer also sees the current readings and the mask
    (so it can learn the same threshold rules as the tabular models), and tuned GRU-D; grid chosen on validation
    machines in the same way.

Protocol (identical for every input, classifier and dataset):
  schedule: AI4I-PMDI realistic schedule, seeds 0-9 (as exp31/exp41); C-MAPSS random mix of the three groups
            (as exp13/exp19), seeds 0-2. FD002 readings are normalized within operating condition with training
            statistics for EVERY input (so all inputs see the same readings);
  folds:    5-fold StratifiedGroupKFold by machine (random_state = seed);
  threshold: 1 false alarm per 100 normal records on inner out-of-fold predictions (4 grouped inner folds of the
            training machines, the chosen configuration refitted in each), never test data;
  measures: PR-AUC, hidden-fault PR-AUC, recall of hidden / fully hidden / visible faults (AI4I only; C-MAPSS has no
            hidden/visible definition: recall of all faults), realised false-alarm rate. Intervals and tests:
            exp44_summary.py (paired bootstrap over machines, pooled over seeds, Holm).

Run:  DATA=ai4i PART=tab SEEDS=0,1 INPUTS=AMA,locf_ind NJOBS=1 python experiments/exp44_strong_baselines.py
Out:  results/predictions/exp44_<data>_<input>_<family>_s<seed>.npz  (p, fold, thr[5], val[5], cfg)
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
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule
from pfi.history import past_features, locf_impute
from pfi.methods import build_features, condition_normalise, _cols, _ind
from pfi.strong import kept_sensors, delta
from pfi.grud import GRUD, make_sequences, _sub
from pfi.runner import log, PRED

NJOBS = int(os.environ.get("NJOBS", 1)); torch.set_num_threads(NJOBS)
DATA = os.environ.get("DATA", "ai4i")
PART = os.environ.get("PART", "tab")
N_CFG = int(os.environ.get("N_CFG", 8))
FA = 1.0
DEFAULT_SEEDS = "0,1,2,3,4,5,6,7,8,9" if DATA == "ai4i" else "0,1,2"
SEEDS = [int(s) for s in os.environ.get("SEEDS", DEFAULT_SEEDS).split(",")]
INPUTS = [m for m in os.environ.get("INPUTS", "").split(",") if m]
FAMILIES = [m for m in os.environ.get("FAMILIES", "xgb,lgbm,logreg,rf,hgb,mlp").split(",") if m]

if DATA == "ai4i":
    ds = load_ai4i(); static = ds.static.astype(float)
else:
    ds = load_cmapss(DATA.upper())
    static = pd.get_dummies(ds.static["cond"].astype(str), prefix="cond", dtype=float)
MULTI = DATA == "fd002"
y, unit = ds.y, ds.unit; n = len(y)


# ------------------------------------------------------------------ classifiers
def xgb_cfg(rng, pos):
    spw = [1.0, float(np.sqrt((1 - pos) / pos)), float((1 - pos) / pos)]
    return dict(n_estimators=int(rng.choice([200, 400, 600])), max_depth=int(rng.integers(3, 9)),
                learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
                subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.5, 1.0)),
                min_child_weight=float(rng.integers(1, 11)), reg_lambda=float(np.exp(rng.uniform(0, np.log(10)))),
                scale_pos_weight=float(rng.choice(spw)))


def lgbm_cfg(rng, pos):
    return dict(n_estimators=int(rng.choice([200, 400, 600])), num_leaves=int(rng.choice([7, 15, 31, 63])),
                learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
                subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.5, 1.0)),
                min_child_samples=int(rng.choice([5, 10, 20, 40])), reg_lambda=float(np.exp(rng.uniform(-3, np.log(10)))),
                is_unbalance=bool(rng.integers(0, 2)))


XGB_DEFAULT = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9)        # thesis setting
LGBM_DEFAULT = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.9)    # exp41 setting


def candidates(family, seed):
    """Configurations tried for one family (the default first)."""
    rng = np.random.default_rng(1000 * seed + 17); pos = y.mean()
    if family == "xgb":
        return [XGB_DEFAULT] + [xgb_cfg(rng, pos) for _ in range(N_CFG)]
    if family == "lgbm":
        return [LGBM_DEFAULT] + [lgbm_cfg(rng, pos) for _ in range(N_CFG)]
    return [{}]                                             # the thesis settings of the classifier comparison


def make(family, cfg, seed):
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if family == "xgb":
        return xgb.XGBClassifier(**cfg, eval_metric="logloss", verbosity=0, n_jobs=NJOBS, tree_method="hist", random_state=seed)
    if family == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(**cfg, subsample_freq=1, deterministic=True, force_row_wise=True, n_jobs=NJOBS,
                                  verbose=-1, random_state=seed)
    if family == "logreg":
        return make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    if family == "rf":
        return make_pipeline(imp(), RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=NJOBS, random_state=seed))
    if family == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=seed)
    if family == "mlp":   # thesis MLP; early stopping on 10% of the fitting records keeps it tractable on FD002
        return make_pipeline(imp(), StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=500,
                                                                    early_stopping=True, random_state=seed))
    raise ValueError(family)


def fit_pred(family, cfg, F, a, b, seed):
    m = make(family, cfg, seed); m.fit(F.iloc[a], y[a])
    return m.predict_proba(F.iloc[b])[:, 1]


def splits(seed):
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for tr, te in outer.split(np.zeros(n), y, unit):
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed + 1).split(tr, y[tr], unit[tr]))
        u = np.unique(unit[tr]); a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(u, groups=u))
        fit_idx = tr[np.isin(unit[tr], u[a])]; val_idx = tr[np.isin(unit[tr], u[b])]
        yield tr, te, inner, fit_idx, val_idx


def threshold(ip, ytr):
    return float(np.quantile(ip[ytr == 0], 1 - FA / 100, method="higher"))


# ------------------------------------------------------------------ inputs
def make_inputs(X, H):
    s = list(X.columns)

    def imputed(kind):
        def build(tr):
            V = X.to_numpy(float); Vt = V[tr]
            if kind in ("mean", "median"):
                fill = (np.nanmean if kind == "mean" else np.nanmedian)(Vt, 0); fill = np.nan_to_num(fill)
                out = np.where(np.isnan(V), fill, V)
            else:
                mu, sd = np.nanmean(Vt, 0), np.nanstd(Vt, 0); sd[sd == 0] = 1
                ref = (Vt - mu) / sd
                if len(ref) > 20000:                       # neighbours from a fixed sample of training records
                    ref = ref[np.random.default_rng(0).choice(len(ref), 20000, replace=False)]
                out = KNNImputer(n_neighbors=5).fit(ref).transform((V - mu) / sd) * sd + mu
            F = pd.DataFrame(out, columns=[f"imp_{c}" for c in s], index=X.index)
            return pd.concat([F, _ind(X), static], axis=1)
        return build

    return {
        "current": lambda tr: pd.concat([X, static], axis=1),
        "mean_ind": imputed("mean"),
        "median_ind": imputed("median"),
        "knn_ind": imputed("knn"),
        "locf": lambda tr: pd.concat([locf_impute(X, H, "last"), static], axis=1),
        "locf_ind": lambda tr: pd.concat([locf_impute(X, H, "last"), _ind(X), static], axis=1),
        "locf_ind_time": lambda tr: pd.concat([locf_impute(X, H, "last"), _ind(X), _cols(H, "stale", s), delta(X, H), static], axis=1),
        # simple sequence model in tabular form: a window of the last three earlier readings of every sensor + ages
        "window": lambda tr: pd.concat([X, _cols(H, "last", s), _cols(H, "lag2", s), _cols(H, "lag3", s), _cols(H, "stale", s), static], axis=1),
        "AMA": lambda tr: pd.concat([X, _cols(H, "last", s), static], axis=1),
        "ev_gate": lambda tr: pd.concat([X, _cols(H, "last", kept_sensors(X, H, y, tr)), static], axis=1),
    }


def readings(seed, complete=False):
    sch = ai4i_realistic(ds, 100 + seed) if DATA == "ai4i" else random_mix(ds, 100 + seed)
    X = ds.X.astype(float) if complete else apply_schedule(ds.X, sch, ds.groups)
    return sch, X


# ------------------------------------------------------------------ tabular run
def run_tabular(seed, name, build_for):
    """build_for(tr) -> feature table. Saves one npz per family; returns {family: (p, thr, val)}."""
    fams = {f: dict(p=np.full(n, np.nan), fold=np.full(n, -1), thr=[], val=[], cfg=[]) for f in FAMILIES}
    for k, (tr, te, inner, fit_idx, val_idx) in enumerate(splits(seed)):
        F = build_for(tr)
        for fam in FAMILIES:
            # every candidate setting is scored by grouped 4-fold inner CV on the training machines; the inner
            # out-of-fold predictions of the chosen setting also give the alarm threshold (one rule for every choice)
            best = (-1.0, None, None)
            for cfg in candidates(fam, seed + k):
                ip = np.full(len(tr), np.nan)
                for a, b in inner:
                    ip[b] = fit_pred(fam, cfg, F, tr[a], tr[b], seed)
                sc = average_precision_score(y[tr], ip)
                if sc > best[0]:
                    best = (sc, cfg, ip)
            sc, cfg, ip = best; R = fams[fam]
            R["p"][te] = fit_pred(fam, cfg, F, tr, te, seed); R["fold"][te] = k
            R["thr"].append(threshold(ip, y[tr])); R["val"].append(sc); R["cfg"].append(cfg)
    for fam, R in fams.items():
        np.savez_compressed(PRED / f"exp44_{DATA}_{name}_{fam}_s{seed}.npz", p=R["p"], fold=R["fold"],
                            thr=np.array(R["thr"]), val=np.array(R["val"]), cfg=json.dumps(R["cfg"]))
    return fams


# ------------------------------------------------------------------ sequence models
class GRUPlus(nn.Module):
    """Simple GRU over each machine's inspections (LOCF-filled standardised values, mask, steps since each sensor was
    last read, static attributes). Its output layer also sees the current inspection's readings and mask directly, so
    it can learn the same 'current value above a limit' rules as a tabular model."""
    def __init__(self, d, d_static, hidden=64):
        super().__init__()
        self.gru = nn.GRU(3 * d + d_static, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 2 * d + d_static, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m, delta_, xlast, st):
        xh = m * x + (1 - m) * xlast
        h, _ = self.gru(torch.cat([xh, m, torch.log1p(delta_), st], 2))
        return self.head(torch.cat([h, xh, m, st], 2)).squeeze(2)


SEQ_GRID = {"gru_plus": [dict(hidden=64, lr=3e-3), dict(hidden=32, lr=3e-3), dict(hidden=128, lr=1e-3), dict(hidden=64, lr=1e-3)],
            "grud": [dict(hidden=64, lr=5e-3), dict(hidden=32, lr=5e-3), dict(hidden=128, lr=1e-3), dict(hidden=64, lr=1e-3)]}
NETS = {"gru_plus": GRUPlus, "grud": GRUD}


def train_seq(net_cls, cfg, s_tr, y_tr, s_va, y_va, seed, epochs=120, patience=12, batch=8):
    torch.manual_seed(seed); np.random.seed(seed)
    net = net_cls(s_tr["x"].shape[2], s_tr["static"].shape[2], cfg["hidden"])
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
    net.load_state_dict(state); net.eval()
    return net, best


def seq_fit_predict(model, cfg, X, fit_idx, pred_idx, seed, return_val=False):
    """Fit on machines of fit_idx (20% of them for early stopping), predict records pred_idx."""
    ufit = np.unique(unit[fit_idx]); r = np.random.default_rng(seed)
    uval = r.choice(ufit, max(1, len(ufit) // 5), replace=False); utr = np.setdiff1d(ufit, uval)
    V = X.to_numpy(float)[fit_idx]; mu = np.nan_to_num(np.nanmean(V, 0)); sd = np.nan_to_num(np.nanstd(V, 0)); sd[sd == 0] = 1

    def seq(units):
        s, idx = make_sequences(X, static, unit, ds.order, units, mu, sd); Y = np.zeros(tuple(s["valid"].shape))
        for b, i in enumerate(idx):
            Y[b, :len(i)] = y[i]
        return s, torch.tensor(Y, dtype=torch.float32), idx
    s_tr, y_tr, _ = seq(utr); s_va, y_va, _ = seq(uval)
    net, best = train_seq(NETS[model], cfg, s_tr, y_tr, s_va, y_va, seed)
    s_te, _, idx_te = seq(np.unique(unit[pred_idx]))
    with torch.no_grad():
        P = torch.sigmoid(net(s_te["x"], s_te["m"], s_te["delta"], s_te["xlast"], s_te["static"])).numpy()
    out = np.full(n, np.nan)
    for b, i in enumerate(idx_te):
        out[i] = P[b, :len(i)]
    return out[pred_idx]


def run_sequence(seed, model, X0):
    p = np.full(n, np.nan); fold = np.full(n, -1); thr, val, cfgs = [], [], []
    for k, (tr, te, inner, fit_idx, val_idx) in enumerate(splits(seed)):
        # FD002: normalise within operating condition with this fold's training machines only (as the tabular inputs)
        X = condition_normalise(X0, ds.static["cond"].to_numpy(), tr) if MULTI else X0
        best = (-1.0, None)
        for cfg in SEQ_GRID[model]:                     # tuning: fit on fit machines, score on validation machines
            pv = seq_fit_predict(model, cfg, X, fit_idx, val_idx, seed)
            sc = average_precision_score(y[val_idx], pv) if y[val_idx].sum() else 0.0
            if sc > best[0]:
                best = (sc, cfg)
        cfg = best[1]
        p[te] = seq_fit_predict(model, cfg, X, tr, te, seed); fold[te] = k
        ip = np.full(len(tr), np.nan)
        for a, b in inner:
            ip[b] = seq_fit_predict(model, cfg, X, tr[a], tr[b], seed)
        thr.append(threshold(ip, y[tr])); val.append(best[0]); cfgs.append(cfg)
    np.savez_compressed(PRED / f"exp44_{DATA}_{model}_seq_s{seed}.npz", p=p, fold=fold, thr=np.array(thr),
                        val=np.array(val), cfg=json.dumps(cfgs))


# ------------------------------------------------------------------ main
for seed in SEEDS:
    sch, X = readings(seed)
    if PART == "tab":
        names = INPUTS or ["current", "mean_ind", "median_ind", "knn_ind", "locf", "locf_ind", "locf_ind_time",
                           "window", "AMA", "ev_gate", "complete"]
        for name in names:
            if all((PRED / f"exp44_{DATA}_{name}_{f}_s{seed}.npz").exists() for f in FAMILIES):
                continue
            t0 = time.time()
            Xin = ds.X.astype(float) if name == "complete" else X
            cache = {}

            def build_for(tr, Xin=Xin, name=name):
                Z = condition_normalise(Xin, ds.static["cond"].to_numpy(), tr) if MULTI else Xin
                H = past_features(Z, unit, ds.order, stats=("last", "stale", "lag2", "lag3"))
                return make_inputs(Z, H)["current" if name == "complete" else name](tr)
            fams = run_tabular(seed, name, build_for)
            log(DATA, seed, name, {f: round(average_precision_score(y, R["p"]), 3) for f, R in fams.items()},
                f"{(time.time() - t0) / 60:.1f} min")
    else:
        for model in (INPUTS or ["gru_plus", "grud"]):
            if (PRED / f"exp44_{DATA}_{model}_seq_s{seed}.npz").exists():
                continue
            t0 = time.time()
            run_sequence(seed, model, X)
            log(DATA, seed, model, f"{(time.time() - t0) / 60:.1f} min")
log("done")
