"""exp56 (Addendum 2): one grid setting (env HIDDEN, LR) of the exp55 code; also saves per-fold validation PR-AUC.
exp55: GRU expert ("gru_plus", the expert S of exp52) on the FULL SCANIA fleet, as a stand-alone baseline
(PREREGISTRATION_router.md, Addendum 1). Same schedules (random_mix, 100 + seed) and outer folds
(StratifiedGroupKFold(5, shuffle, random_state=seed), grouped by truck) as exp50 FULL and exp22, so predictions are
paired record by record with router_CH. Fixed setting hidden 128, lr 1e-3; 20% of the training trucks for early
stopping on PR-AUC (max 60 epochs, patience 8). Memory: inputs are built once per fold as flat float32 arrays and
trucks are batched by similar length (padding only to the longest truck in the batch); the model is unchanged.
Out: results/predictions/exp55_scania_full_gru_s<seed>.npz, results/exp55_scania_full_gru.csv
Run: NJOBS=6 SEEDS=0,1,2 python experiments/exp55_scania_full_gru.py
"""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from pfi.data_scania import load_scania
from pfi.schedules import random_mix, apply_schedule
from pfi.runner import append, log, PRED

NJOBS = int(os.environ.get("NJOBS", 6)); torch.set_num_threads(NJOBS)
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
HIDDEN, LR = int(os.environ.get("HIDDEN", 128)), float(os.environ.get("LR", 1e-3)); EPOCHS, PATIENCE, BATCH = 60, 8, 64
TAG = f"h{HIDDEN}_lr{LR:g}"
ds = load_scania(10_000_000, 24); y, unit = ds.y, ds.unit; n = len(y); ST = ds.static.to_numpy(np.float32)
U, uid = np.unique(unit, return_inverse=True)
ORDER = np.lexsort((np.arange(n), ds.order, uid))            # records grouped by truck, in time order
starts = np.searchsorted(uid[ORDER], np.arange(len(U))); ends = np.append(starts[1:], n)


class GRUPlus(nn.Module):                                        # identical to exp44 / exp52
    def __init__(self, d, d_static, hidden=64):
        super().__init__()
        self.gru = nn.GRU(3 * d + d_static, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 2 * d + d_static, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, m, delta_, xlast, st):
        xh = m * x + (1 - m) * xlast
        h, _ = self.gru(torch.cat([xh, m, torch.log1p(delta_), st], 2))
        return self.head(torch.cat([h, xh, m, st], 2)).squeeze(2)


def flat_inputs(Xobs, fit):
    """x, mask, time since last reading, last earlier value: one row per record (float32), in ORDER."""
    V = Xobs.to_numpy(np.float32); mu = np.nan_to_num(np.nanmean(V[fit], 0)); sd = np.nan_to_num(np.nanstd(V[fit], 0)); sd[sd == 0] = 1
    V = ((V - mu) / sd)[ORDER]; M = ~np.isnan(V); X = np.nan_to_num(V).astype(np.float32)
    DL = np.zeros_like(X); XL = np.zeros_like(X)
    for a, b in zip(starts, ends):
        last = np.zeros(X.shape[1], np.float32); since = np.zeros(X.shape[1], np.float32)
        for t in range(a, b):
            DL[t] = since; XL[t] = last
            last = np.where(M[t], X[t], last); since = np.where(M[t], 1.0, since + 1.0)
    return X, M.astype(np.float32), DL, XL, ST[ORDER], y[ORDER].astype(np.float32)


def batch(F, trucks):
    L = ends[trucks] - starts[trucks]; T = L.max(); out = []
    for A in F:
        Z = np.zeros((len(trucks), T) + A.shape[1:], np.float32)
        for k, (a, l) in enumerate(zip(starts[trucks], L)):
            Z[k, :l] = A[a:a + l]
        out.append(torch.from_numpy(Z))
    valid = torch.from_numpy(np.arange(T)[None, :] < L[:, None])
    return out, valid


def batches(trucks, rng=None):
    t = trucks[np.argsort(ends[trucks] - starts[trucks], kind="stable")]
    chunks = [t[i:i + BATCH] for i in range(0, len(t), BATCH)]
    if rng is not None:
        rng.shuffle(chunks)
    return chunks


def predict(net, F, trucks):
    out = {}
    net.eval()
    with torch.no_grad():
        for c in batches(trucks):
            (x, m, dl, xl, st, _), v = batch(F, c); p = torch.sigmoid(net(x, m, dl, xl, st)).numpy()
            for k, tr in enumerate(c):
                out[tr] = p[k, :ends[tr] - starts[tr]]
    return out


ALL = []
for seed in SEEDS:
    t0 = time.time(); sch = np.asarray(random_mix(ds, 100 + seed)); X0 = apply_schedule(ds.X, sch, ds.groups)
    P = np.full(n, np.nan); VAL = np.zeros(5); outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(np.zeros(n), y, unit)):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        F = flat_inputs(X0, tr)
        ufit = np.unique(uid[tr]); uval = rng.choice(ufit, max(1, len(ufit) // 5), replace=False); utr = np.setdiff1d(ufit, uval)
        net = GRUPlus(F[0].shape[1], F[4].shape[1], HIDDEN); opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
        ytr = np.concatenate([F[5][starts[u]:ends[u]] for u in utr])
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(20.0, float((ytr == 0).sum() / max(1, (ytr == 1).sum())))))
        yval = np.concatenate([F[5][starts[u]:ends[u]] for u in uval]); best, state, bad = -1.0, None, 0
        for ep in range(EPOCHS):
            net.train()
            for c in batches(utr, rng):
                (x, m, dl, xl, st, yy), v = batch(F, c)
                opt.zero_grad(); loss = lossf(net(x, m, dl, xl, st)[v], yy[v]); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
            pv = predict(net, F, uval); sc = average_precision_score(yval, np.concatenate([pv[u] for u in uval]))
            if sc > best + 1e-4:
                best, bad = sc, 0; state = {q: w.clone() for q, w in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        VAL[k] = best; net.load_state_dict(state); ute = np.unique(uid[te]); pt = predict(net, F, ute)
        for u in ute:
            P[ORDER[starts[u]:ends[u]]] = pt[u]
        del F
        log("gru56", TAG, seed, "fold", k, f"epochs {ep + 1}", f"val PR-AUC {best:.4f}", f"{(time.time() - t0) / 60:.1f} min")
    np.savez_compressed(PRED / f"exp56_scania_gru_{TAG}_s{seed}.npz", p=P, val=VAL)
    ALL.append(dict(setting=TAG, seed=seed, PR_AUC=average_precision_score(y, P))); log("gru56", TAG, seed, ALL[-1])
    append(ALL, f"exp56_scania_gru_{TAG}.csv")
log("done")
