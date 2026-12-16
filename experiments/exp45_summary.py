"""Summary and figures of exp45 (systematic grid of continuous missing observations and inspection-scheme changes).

1. Grid table: for every dataset x schedule x outage rate x mean outage length, mean over seeds of the evidence
   retention rate (slow sensors / fast sensors / all), the mean age of the replaced readings, PR-AUC of current
   readings, AMA and the static evidence gate, and the gains with 95% paired-bootstrap intervals over machines.
2. Gain by age of history: every record is assigned the mean age (inspections) of the last readings that stand in for
   its currently missing sensors. Within each age band, PR-AUC(AMA) - PR-AUC(current) on the records of that band
   (all grid cells of a dataset pooled), with bootstrap intervals. Failure threshold of the GAIN = first age band whose
   interval includes zero; failure threshold of the EVIDENCE (E < 0.5) comes from exp42 and from the grid's E.
3. Schedule change: train schedule x test schedule matrices of the gain and of E.
Out: results/exp45_grid_summary.csv, exp45_gain_by_age.csv, exp45_thresholds.csv, exp45_schedule_change.csv,
     overleaf figures f60_missing_grid.png, f61_gain_by_age.png, f62_schedule_change.png
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, round_robin, apply_schedule, add_outages
from pfi.history import past_features
from pfi.runner import RES, PRED, log

B = int(os.environ.get("B", 1000)); OUT = PRED / "exp45"
FIGDIR = Path(__file__).resolve().parents[2] / "overleaf_git" / "figures"
SLOW = {"ai4i": ["air", "proc", "wear"]}; FAST = {"ai4i": ["rpm", "torque"]}
AGE_BINS = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 40), (41, 80), (81, 160), (161, 10**9)]
LAB = lambda lo, hi: f"{lo}-{hi}" if hi < 10**8 else f">{lo - 1}"
NAMES = {"ai4i": "AI4I-PMDI", "fd001": "C-MAPSS FD001", "fd002": "C-MAPSS FD002 (normalized)"}
DS = {}


def dataset(d):
    if d not in DS:
        DS[d] = load_ai4i() if d == "ai4i" else load_cmapss(d.upper())
    return DS[d]


def sched(d, name, seed):
    ds = dataset(d)
    return {"realistic": lambda: ai4i_realistic(ds, 100 + seed), "uniform": lambda: random_mix(ds, 100 + seed),
            "A-heavy": lambda: random_mix(ds, 100 + seed, [0.6, 0.2, 0.2]), "C-heavy": lambda: random_mix(ds, 100 + seed, [0.2, 0.2, 0.6]),
            "rare-C": lambda: random_mix(ds, 100 + seed, [0.45, 0.45, 0.10]), "round-robin": lambda: round_robin(ds, 100 + seed)}[name]()


def draws_for(d):
    ds = dataset(d); u = np.unique(ds.unit); idx = {k: np.where(ds.unit == k)[0] for k in u}; r = np.random.default_rng(1)
    return [np.concatenate([idx[k] for k in r.choice(u, len(u))]) for _ in range(B)]


def gain_ci(y, pa, pb, draws, sel=None):
    """mean over cells of PR(a)-PR(b), with bootstrap interval; pa/pb/y are lists over cells (same records)."""
    obs, D = [], np.zeros(B)
    for yy, a, b in zip(y, pa, pb):
        s = np.ones(len(yy), bool) if sel is None else sel
        obs.append(average_precision_score(yy[s], a[s]) - average_precision_score(yy[s], b[s]))
    for j, ii in enumerate(draws):
        v = []
        for k, (yy, a, b) in enumerate(zip(y, pa, pb)):
            jj = ii if sel is None else ii[sel[k][ii]] if isinstance(sel, list) else ii
            if yy[jj].sum() == 0 or yy[jj].sum() == len(jj):
                continue
            v.append(average_precision_score(yy[jj], a[jj]) - average_precision_score(yy[jj], b[jj]))
        D[j] = np.mean(v) if v else np.nan
    lo, hi = np.nanpercentile(D, [2.5, 97.5]); p = max(min(1.0, 2 * min(np.nanmean(D <= 0), np.nanmean(D >= 0))), 1 / B)
    return float(np.mean(obs)), lo, hi, p


rows, age_rows = [], []
for d in ("ai4i", "fd001", "fd002"):
    f = RES / f"exp45_A_{d}.csv"
    if not f.exists():
        continue
    A = pd.read_csv(f); ds = dataset(d); y = ds.y; draws = draws_for(d)
    sens = list(ds.X.columns); slow = SLOW.get(d, sens); fast = FAST.get(d, [])
    A["E_slow"] = A[[f"E_{c}" for c in slow]].median(axis=1)
    A["E_fast"] = A[[f"E_{c}" for c in fast]].median(axis=1) if fast else np.nan
    A["age_mean"] = A[[f"age_{c}" for c in sens]].mean(axis=1)
    per_age = {}     # (age band) -> lists of (y, pAMA, pcur, selection)
    for key, g in A.groupby(["schedule", "rate", "L"]):
        sname, rate, L = key; ys, pa, pc, pg = [], [], [], []
        for seed in sorted(g.seed):
            z = np.load(OUT / f"{d}_{sname}_r{rate}_L{L}_s{seed}.npz"); ys.append(y); pa.append(z["AMA"]); pc.append(z["current"]); pg.append(z["ev_gate"])
            # age of the history standing in for each record's missing sensors (same outage draw as exp45)
            X0 = apply_schedule(ds.X, sched(d, sname, seed), ds.groups)
            X = add_outages(X0, ds, L, rate, 1000 + seed) if L else X0
            H = past_features(X, ds.unit, ds.order, stats=("stale",))
            miss = X.isna().to_numpy(); ages = H[[f"stale_{c}" for c in sens]].to_numpy(float)
            rec_age = np.nanmean(np.where(miss, ages, np.nan), axis=1)
            for lo, hi in AGE_BINS:
                sel = (rec_age >= lo) & (rec_age <= hi)
                if sel.sum():
                    per_age.setdefault(LAB(lo, hi), []).append((y, z["AMA"], z["current"], sel))
        gm, glo, ghi, gp = gain_ci(ys, pa, pc, draws)
        hm, hlo, hhi, hp = gain_ci(ys, pg, pa, draws)
        rows.append(dict(dataset=d, schedule=sname, rate=rate, L=L, seeds=len(g), missing_share=g.missing_share.mean(),
                         age_mean=g.age_mean.mean(), E_slow=g.E_slow.mean(), E_fast=g.E_fast.mean(),
                         PR_current=g.PR_current.mean(), PR_AMA=g.PR_AMA.mean(), PR_ev_gate=g.PR_ev_gate.mean(),
                         gain=gm, gain_lo=glo, gain_hi=ghi, gain_p=gp, gate_gain=hm, gate_lo=hlo, gate_hi=hhi, gate_p=hp))
        log(d, key, round(gm, 3), (round(glo, 3), round(ghi, 3)))
    # gain by age band, pooled over all grid cells of this dataset
    for lo, hi in AGE_BINS:
        lab = LAB(lo, hi); L_ = per_age.get(lab, [])
        if not L_:
            continue
        nf = sum(int(t[0][t[3]].sum()) for t in L_)
        if nf < 20:
            age_rows.append(dict(dataset=d, age=lab, cells=len(L_), faults=nf)); continue
        obs, D = [], []
        for yy, a, b, s in L_:
            if 0 < yy[s].sum() < s.sum():
                obs.append(average_precision_score(yy[s], a[s]) - average_precision_score(yy[s], b[s]))
        rng = np.random.default_rng(7)
        for j in range(B):                       # resample machines inside each pooled cell
            ii = draws[j]; v = []
            for yy, a, b, s in L_[:: max(1, len(L_) // 30)]:      # at most ~30 cells per draw for speed
                jj = ii[s[ii]]
                if 0 < yy[jj].sum() < len(jj):
                    v.append(average_precision_score(yy[jj], a[jj]) - average_precision_score(yy[jj], b[jj]))
            D.append(np.mean(v) if v else np.nan)
        lo_, hi_ = np.nanpercentile(D, [2.5, 97.5])
        age_rows.append(dict(dataset=d, age=lab, cells=len(L_), faults=nf, gain=np.mean(obs), lo=lo_, hi=hi_))
        log(d, "age", lab, round(np.mean(obs), 3), (round(lo_, 3), round(hi_, 3)))

G = pd.DataFrame(rows); G.to_csv(RES / "exp45_grid_summary.csv", index=False)
GA = pd.DataFrame(age_rows); GA.to_csv(RES / "exp45_gain_by_age.csv", index=False)

# thresholds: evidence (first L with E_slow < 0.5) and gain (first age band whose interval includes zero)
th = []
for d, g in GA.groupby("dataset"):
    g = g.dropna(subset=["gain"]).reset_index(drop=True)
    # failure threshold = first age band from which the interval includes zero in that band and every older band
    sig = (g.lo > 0).to_numpy(); last_sig = np.where(sig)[0].max() if sig.any() else -1
    th.append(dict(dataset=d, kind="gain of history (PR-AUC) by age of the replaced reading",
                   threshold=g.age.iloc[last_sig + 1] if last_sig + 1 < len(g) else f"none up to {g.age.iloc[-1]}"))
for (d, s, r), g in G.groupby(["dataset", "schedule", "rate"]):
    g = g.sort_values("L"); bad = g[g.E_slow < 0.5]; neg = g[g.gain_lo <= 0]
    th.append(dict(dataset=d, kind=f"schedule {s}, outage rate {r}: E of slow sensors < 0.5",
                   threshold=int(bad.L.iloc[0]) if len(bad) else f"none up to L={int(g.L.max())}"))
    th.append(dict(dataset=d, kind=f"schedule {s}, outage rate {r}: gain interval includes 0",
                   threshold=int(neg.L.iloc[0]) if len(neg) else f"none up to L={int(g.L.max())}"))
pd.DataFrame(th).to_csv(RES / "exp45_thresholds.csv", index=False)

# schedule change
SC = []
for d in ("ai4i", "fd001", "fd002"):
    f = RES / f"exp45_B_{d}.csv"
    if f.exists():
        Bt = pd.read_csv(f); ds = dataset(d)
        Bt["gain"] = Bt.PR_AMA - Bt.PR_current; Bt["gate_gain"] = Bt.PR_ev_gate - Bt.PR_AMA
        Bt["E_slow"] = Bt[[f"E_{c}" for c in SLOW.get(d, list(ds.X.columns))]].median(axis=1)
        if d in FAST:
            Bt["E_fast"] = Bt[[f"E_{c}" for c in FAST[d]]].median(axis=1)
        Bt["same"] = Bt.train_schedule == Bt.test_schedule
        SC.append(Bt.groupby(["dataset", "train_schedule", "test_schedule", "same"]).mean(numeric_only=True).reset_index())
if SC:
    S = pd.concat(SC); S.to_csv(RES / "exp45_schedule_change.csv", index=False)

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ds_list = [d for d in ("ai4i", "fd001", "fd002") if (G.dataset == d).any()]
fig, axes = plt.subplots(2, len(ds_list), figsize=(4.3 * len(ds_list), 6.8), squeeze=False)
for j, d in enumerate(ds_list):
    g = G[G.dataset == d]
    for (s, r), gg in g.groupby(["schedule", "rate"]):
        gg = gg.sort_values("L"); x = np.arange(len(gg)); lab = f"{s}" + (f", rate {r}" if r != 0.3 else "")
        ls = "-" if r == 0.3 else (":" if r == 0.1 else "--")
        axes[0, j].plot(x, gg.E_slow, ls, marker="o", ms=3, lw=1.2, label=lab)
        axes[1, j].plot(x, gg.gain, ls, marker="o", ms=3, lw=1.2, label=lab)
        axes[1, j].fill_between(x, gg.gain_lo, gg.gain_hi, alpha=0.12)
    for i in (0, 1):
        axes[i, j].set_xticks(range(len(sorted(g.L.unique())))); axes[i, j].set_xticklabels([str(int(v)) for v in sorted(g.L.unique())])
    axes[0, j].axhline(0.5, color="k", ls="--", lw=0.8); axes[1, j].axhline(0, color="k", lw=0.8)
    axes[0, j].set_title(NAMES[d], fontsize=10)
    axes[0, j].set_ylabel("Evidence retention E\n(slow sensors; C-MAPSS: median)" if j == 0 else "", fontsize=9)
    axes[1, j].set_ylabel("PR-AUC gain of AMA\nover current readings" if j == 0 else "", fontsize=9)
    axes[1, j].set_xlabel("Mean outage length (consecutive missed inspections)")
    axes[0, j].set_ylim(0, 1.25)
h, l = axes[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(FIGDIR / "f60_missing_grid.png", dpi=200); plt.close()

if len(GA):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for d, g in GA.dropna(subset=["gain"]).groupby("dataset"):
        order = [LAB(lo, hi) for lo, hi in AGE_BINS]; x = np.array([order.index(a) for a in g.age])
        ax.plot(x, g.gain, marker="o", label=NAMES[d]); ax.fill_between(x, g.lo, g.hi, alpha=0.15)
    order = [LAB(lo, hi) for lo, hi in AGE_BINS]
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, fontsize=8)
    ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("Mean age of the readings that replace the missing ones (inspections)")
    ax.set_ylabel("PR-AUC gain of AMA over current"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIGDIR / "f61_gain_by_age.png", dpi=200); plt.close()

if SC:
    S = pd.concat(SC); Sa = S[S.dataset == "ai4i"]
    if len(Sa):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        sc = ["realistic", "uniform", "A-heavy", "C-heavy", "rare-C", "round-robin"]
        for ax, col, title in zip(axes, ["gain", "gate_gain"], ["Gain of AMA over current readings", "Gain of the evidence gate over AMA"]):
            M = Sa.pivot(index="train_schedule", columns="test_schedule", values=col).reindex(index=sc, columns=sc)
            im = ax.imshow(M.values, cmap="RdBu", vmin=-0.2 if col == "gain" else -0.05, vmax=0.2 if col == "gain" else 0.05)
            for i in range(len(sc)):
                for k in range(len(sc)):
                    ax.text(k, i, f"{M.values[i, k]:+.3f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(len(sc))); ax.set_xticklabels(sc, rotation=35, fontsize=8); ax.set_yticks(range(len(sc))); ax.set_yticklabels(sc, fontsize=8)
            ax.set_xlabel("Schedule of the test machines"); ax.set_ylabel("Schedule of the training machines"); ax.set_title(title, fontsize=9)
        plt.tight_layout(); plt.savefig(FIGDIR / "f62_schedule_change.png", dpi=200); plt.close()
log("done")
