"""Prof. Xu's comments of 16 Dec 2026, requirement 2: stratified mechanism analysis of the evidence retention rate.

Evidence retention rate (thesis Chapter 5, Equation eq:evidence), offline, one sensor at a time:
    S(v)  = 2 |AUC(v) - 0.5|                       separation of faults from normal records by value v
    E     = S(last earlier reading of j) / S(true current value of j)
computed on the records where sensor j is NOT measured now and has an earlier reading (the case in which history
replaces a missing reading). The true current value is known because schedules are simulated from complete data;
it is never given to any model. E is undefined (NaN) when S(true) < 0.02 or a stratum has fewer than 5 faults.

Reconstruction accuracy on the same records: R^2 and normalised MAE (MAE divided by the sensor's standard deviation).

Strata (the six asked for):
  1 sensor and sensor group                          (all datasets)
  2 fault type x inspection group                    (AI4I-PMDI)
  3 hidden / partly hidden / fully hidden / visible  (AI4I-PMDI)
  4 continuous missing length (outages)              (AI4I-PMDI, C-MAPSS FD001, FD002 normalised)
  5 reading timeliness: age in inspections; AI4I-PMDI also elapsed days
  6 operating-condition change since the last reading (C-MAPSS FD002, raw and normalised)
plus the inspection schedule (five schedules, AI4I-PMDI) for the schedule-change part.

Out: results/exp42_evidence_strata.csv (long table), results/exp42_failure_thresholds.csv,
     results/exp42_evidence_vs_reconstruction.csv, figures in results/figures/exp42_*.png
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, round_robin, apply_schedule, add_outages, hidden_mask, visible_mask
from pfi.history import past_features
from pfi.methods import condition_normalise
from pfi.runner import log, RES

SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
OUTAGES = [0, 2, 5, 10, 20, 40, 80]                       # mean outage length (consecutive missed inspections); 0 = none
AGE_BINS = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 40), (41, 80), (81, 160), (161, 10**9)]
DAY_BINS = [(0, 6.999), (7, 29.999), (30, 89.999), (90, 179.999), (180, 364.999), (365, 10**9)]
CAUSAL = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}
FIG = RES / "figures"; FIG.mkdir(exist_ok=True)


def sep(v, yy):
    ok = ~np.isnan(v)
    if ok.sum() < 30 or len(np.unique(yy[ok])) < 2:
        return np.nan
    return 2 * abs(roc_auc_score(yy[ok], v[ok]) - 0.5)


def cell(last, true, yy, sd):
    """E, R^2, nMAE on one stratum (arrays already restricted to it)."""
    npos = int(yy.sum())
    s_true, s_last = sep(true, yy), sep(last, yy)
    E = s_last / s_true if (npos >= 5 and not np.isnan(s_true) and not np.isnan(s_last) and s_true >= 0.02) else np.nan
    err = last - true; ss = ((true - true.mean()) ** 2).sum()
    r2 = 1 - (err ** 2).sum() / ss if ss > 0 else np.nan
    return dict(n=len(yy), n_faults=npos, S_true=s_true, S_last=s_last, E=E, R2=r2, nMAE=np.abs(err).mean() / sd)


def bins_of(a, edges):
    out = np.full(len(a), "", dtype=object)
    for lo, hi in edges:
        hi_lab = int(round(hi)); lab = (f"{lo}-{hi_lab}" if hi == int(hi) else f"{lo}-<{hi_lab}") if hi < 10**8 else f">={lo}"
        out[(a >= lo) & (a <= hi)] = lab
    return out


rows = []


def add(**kw):
    rows.append(kw)


# ------------------------------------------------------------------ AI4I-PMDI
ds = load_ai4i(); y = ds.y; mode = ds.meta["mode"]; grp_of = {s: g for g, ss in ds.groups.items() for s in ss}
SD = ds.X.std().to_dict()
schedules = {"realistic": lambda s: ai4i_realistic(ds, 100 + s), "uniform": lambda s: random_mix(ds, 100 + s),
             "A-heavy": lambda s: random_mix(ds, 100 + s, [0.6, 0.2, 0.2]), "C-heavy": lambda s: random_mix(ds, 100 + s, [0.2, 0.2, 0.6]),
             "rare-C": lambda s: random_mix(ds, 100 + s, [0.45, 0.45, 0.10]), "round-robin": lambda s: round_robin(ds, 100 + s)}
for seed in SEEDS:
    for sname, mk in schedules.items():
        sch = mk(seed); X0 = apply_schedule(ds.X, sch, ds.groups)
        for L in (OUTAGES if sname == "realistic" else [0]):
            X = add_outages(X0, ds, L, 0.3, 1000 + seed) if L else X0
            H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
            Tm = pd.DataFrame({c: np.where(X[c].notna(), ds.order.astype(float), np.nan) for c in X.columns})
            Tl = past_features(Tm, ds.unit, ds.order, stats=("last",))
            hid, vis = hidden_mask(ds, sch), visible_mask(ds, sch)
            fully = np.array([h and not (CAUSAL[m] & set(ds.groups[g])) for h, m, g in zip(hid, mode, sch)])
            partly = hid & ~fully; normal = y == 0
            for c in X.columns:
                last = H[f"last_{c}"].to_numpy(float); age = H[f"stale_{c}"].to_numpy(float)
                true = ds.X[c].to_numpy(float); days = (ds.order - Tl[f"last_{c}"].to_numpy(float)) / 86400
                base = X[c].isna().to_numpy() & ~np.isnan(last)        # sensor missing now, has history
                common = dict(dataset="AI4I-PMDI", history="raw", schedule=sname, outage_mean=L, seed=seed,
                              sensor=c, sensor_group=grp_of.get(c, ""))
                add(stratum="sensor", level="all", **common, **cell(last[base], true[base], y[base], SD[c]))
                if sname != "realistic" or L:
                    if L:   # missing-length curve under outages
                        ab = bins_of(age, AGE_BINS)
                        for lv in pd.unique(ab[base]):
                            k = base & (ab == lv)
                            add(stratum="age", level=lv, **common, **cell(last[k], true[k], y[k], SD[c]))
                    continue
                # 5 timeliness (no outages, realistic schedule)
                for name, a, edges in (("age", age, AGE_BINS), ("elapsed_days", days, DAY_BINS)):
                    ab = bins_of(a, edges)
                    for lv in pd.unique(ab[base]):
                        k = base & (ab == lv)
                        add(stratum=name, level=lv, **common, **cell(last[k], true[k], y[k], SD[c]))
                # 3 hidden / partly / fully / visible: positives of that kind vs all normal records
                for name, pos in (("hidden", hid), ("partly hidden", partly), ("fully hidden", fully), ("visible", vis)):
                    k = base & (pos | normal)
                    add(stratum="fault visibility", level=name, **common, **cell(last[k], true[k], y[k], SD[c]))
                # 2 fault type x inspection group: only causal sensors that the group does not measure
                for m, cs in CAUSAL.items():
                    if c not in cs:
                        continue
                    for g in ds.groups:
                        if c in ds.groups[g]:
                            continue
                        k = base & (sch == g) & ((mode == m) | normal)
                        add(stratum="fault type x group", level=f"{m} under {g}", **common, **cell(last[k], true[k], y[k], SD[c]))
    log("AI4I seed", seed, "done")

# ------------------------------------------------------------------ C-MAPSS
for fd in ("FD001", "FD002"):
    cm = load_cmapss(fd); yc = cm.y; cond = cm.static["cond"].to_numpy(); allr = np.arange(len(yc))
    grp_c = {s: g for g, ss in cm.groups.items() for s in ss}; multi = len(np.unique(cond)) > 1
    for seed in SEEDS:
        X0 = apply_schedule(cm.X, random_mix(cm, 100 + seed), cm.groups)
        for L in OUTAGES:
            Xr = add_outages(X0, cm, L, 0.3, 1000 + seed) if L else X0
            variants = {"raw": (Xr, cm.X)}
            if multi:
                variants["normalised"] = (condition_normalise(Xr, cond, allr), condition_normalise(cm.X, cond, allr))
            Cm = pd.DataFrame({c: np.where(Xr[c].notna(), cond, np.nan) for c in Xr.columns})
            lastcond = past_features(Cm, cm.unit, cm.order, stats=("last",))
            for hname, (X, Xtrue) in variants.items():
                H = past_features(X, cm.unit, cm.order, stats=("last", "stale")); SDc = Xtrue.std().to_dict()
                for c in X.columns:
                    last = H[f"last_{c}"].to_numpy(float); age = H[f"stale_{c}"].to_numpy(float); true = Xtrue[c].to_numpy(float)
                    base = X[c].isna().to_numpy() & ~np.isnan(last)
                    common = dict(dataset=f"C-MAPSS {fd}", history=hname, schedule="uniform", outage_mean=L, seed=seed,
                                  sensor=c, sensor_group=grp_c[c])
                    add(stratum="sensor", level="all", **common, **cell(last[base], true[base], yc[base], SDc[c]))
                    if L == 0:
                        if multi:
                            ch = lastcond[f"last_{c}"].to_numpy() != cond
                            for name, k in (("same condition", base & ~ch), ("condition changed", base & ch)):
                                add(stratum="condition change", level=name, **common, **cell(last[k], true[k], yc[k], SDc[c]))
                    ab = bins_of(age, AGE_BINS)
                    for lv in pd.unique(ab[base]):
                        k = base & (ab == lv)
                        add(stratum="age", level=lv, **common, **cell(last[k], true[k], yc[k], SDc[c]))
        log(fd, "seed", seed, "done")

R = pd.DataFrame(rows); R.to_csv(RES / "exp42_evidence_strata.csv", index=False)

# ------------------------------------------------------------------ summaries
key = ["dataset", "history", "schedule", "outage_mean", "stratum", "level", "sensor", "sensor_group"]
S = R.groupby(key, dropna=False).agg(n=("n", "mean"), n_faults=("n_faults", "mean"), E=("E", "mean"), E_sd=("E", "std"),
                                     R2=("R2", "mean"), nMAE=("nMAE", "mean")).reset_index()
S.to_csv(RES / "exp42_evidence_strata_summary.csv", index=False)

# failure thresholds: first age bin (all outage settings pooled) where mean E < 0.5
order = [f"{lo}-{hi}" if hi < 10**8 else f">={lo}" for lo, hi in AGE_BINS]
A = R[R.stratum == "age"].groupby(["dataset", "history", "sensor", "level"]).agg(E=("E", "mean"), n=("n", "sum")).reset_index()
thr = []
for (d, h, c), g in A.groupby(["dataset", "history", "sensor"]):
    g = g.set_index("level").reindex([o for o in order if o in set(g.level)])
    below = [lv for lv, e in g.E.items() if not np.isnan(e) and e < 0.5]
    thr.append(dict(dataset=d, history=h, sensor=c, E_age1=g.E.iloc[0] if len(g) else np.nan,
                    first_age_bin_below_0_5=below[0] if below else "none up to " + g.index[-1]))
pd.DataFrame(thr).to_csv(RES / "exp42_failure_thresholds.csv", index=False)

# evidence vs reconstruction: cells = (dataset, history, sensor, age bin) from the age strata, seeds averaged
C = R[(R.stratum == "age") & R.E.notna()].groupby(["dataset", "history", "sensor", "level"]).agg(
    E=("E", "mean"), R2=("R2", "mean"), nMAE=("nMAE", "mean"), n=("n", "sum")).reset_index()
C.to_csv(RES / "exp42_evidence_vs_reconstruction.csv", index=False)
rho_r2 = spearmanr(C.E, C.R2); rho_mae = spearmanr(C.E, C.nMAE)
low_r2_high_e = ((C.R2 < 0.5) & (C.E >= 0.8)).sum(); low_r2 = (C.R2 < 0.5).sum()
log("cells", len(C), "Spearman E~R2", round(rho_r2.statistic, 3), "p", rho_r2.pvalue,
    "| E~nMAE", round(rho_mae.statistic, 3), "p", rho_mae.pvalue, "| R2<0.5 cells:", low_r2, "of which E>=0.8:", low_r2_high_e)
pd.DataFrame([dict(cells=len(C), spearman_E_R2=rho_r2.statistic, p_E_R2=rho_r2.pvalue, spearman_E_nMAE=rho_mae.statistic,
                   p_E_nMAE=rho_mae.pvalue, cells_R2_below_0_5=int(low_r2), of_which_E_at_least_0_8=int(low_r2_high_e))]
             ).to_csv(RES / "exp42_evidence_vs_reconstruction_stats.csv", index=False)

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, (d, h) in zip(axes, [("AI4I-PMDI", "raw"), ("C-MAPSS FD001", "raw"), ("C-MAPSS FD002", "normalised")]):
    g = A[(A.dataset == d) & (A.history == h)]
    for c, gc in g.groupby("sensor"):
        gc = gc.set_index("level").reindex([o for o in order if o in set(gc.level)])
        ax.plot(range(len(gc)), gc.E.values, marker="o", ms=3, lw=1, label=c)
    ax.axhline(0.5, color="k", ls="--", lw=0.8); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, fontsize=7)
    ax.set_title(f"{d} ({h})", fontsize=9); ax.set_xlabel("Age of last reading (inspections)", fontsize=8)
    ax.legend(fontsize=6, ncol=2)
axes[0].set_ylabel("Evidence retention rate E")
plt.tight_layout(); plt.savefig(FIG / "exp42_evidence_vs_age.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(5.5, 4))
for d, g in C.groupby("dataset"):
    ax.scatter(g.R2.clip(-2, 1), g.E, s=10, alpha=0.6, label=d)
ax.axhline(0.5, color="k", ls="--", lw=0.8); ax.axvline(0.5, color="grey", ls=":", lw=0.8)
ax.set_xlabel("Reconstruction R$^2$ of the last reading (clipped at -2)"); ax.set_ylabel("Evidence retention rate E")
ax.set_title(f"Spearman rho(E, R$^2$) = {rho_r2.statistic:.2f}", fontsize=9); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "exp42_evidence_vs_r2.png", dpi=200); plt.close()
log("done")
