"""Thesis figures for exp42 (Chapter 5): evidence retention vs age and outage length, and vs reconstruction accuracy.
Out: overleaf_git/figures/f58_evidence_missing_length.png, f59_evidence_vs_reconstruction.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
OUT = ROOT.parent / "overleaf_git" / "figures"
R = pd.read_csv(RES / "exp42_evidence_strata.csv")
ORDER = ["1-1", "2-3", "4-6", "7-10", "11-20", "21-40", "41-80", "81-160"]   # >=161 has too few records to show
SETS = [("AI4I-PMDI", "raw", "AI4I-PMDI, temperatures and tool wear", "#1f6fb2", ["air", "proc", "wear"]),
        ("AI4I-PMDI", "raw", "AI4I-PMDI, speed and torque", "#c8553d", ["rpm", "torque"]),
        ("C-MAPSS FD001", "raw", "C-MAPSS FD001", "#2a9d5c", None),
        ("C-MAPSS FD002", "normalised", "C-MAPSS FD002, normalised", "#7a4fb0", None)]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
A = R[R.stratum == "age"]
for d, h, lab, col, sens in SETS:
    a = A[(A.dataset == d) & (A.history == h)]
    if sens:
        a = a[a.sensor.isin(sens)]
    t = a.groupby(["sensor", "level"]).E.mean().unstack(0).reindex(ORDER)
    med = t.median(axis=1); lo = t.quantile(0.25, axis=1); hi = t.quantile(0.75, axis=1); x = np.arange(len(ORDER))
    ok = med.notna().to_numpy()
    ax[0].plot(x[ok], med[ok], marker="o", ms=3.5, color=col, label=lab)
    ax[0].fill_between(x[ok], lo[ok], hi[ok], color=col, alpha=0.15, lw=0)
ax[0].axhline(0.5, color="k", ls="--", lw=0.8); ax[0].text(0.05, 0.52, "cut-off 0.5", fontsize=7)
ax[0].set_xticks(range(len(ORDER))); ax[0].set_xticklabels(ORDER, rotation=35)
ax[0].set_xlabel("Age of the last reading (inspections)"); ax[0].set_ylabel("Evidence retention rate E")
ax[0].set_ylim(0, 1.25); ax[0].set_title("(a) By age of the last reading (median and interquartile range over sensors)", fontsize=8.5)

S = R[(R.stratum == "sensor") & (R.schedule.isin(["realistic", "uniform"]))]
for d, h, lab, col, sens in SETS:
    s = S[(S.dataset == d) & (S.history == h)]
    if d == "AI4I-PMDI":
        s = s[s.schedule == "realistic"]
    if sens:
        s = s[s.sensor.isin(sens)]
    t = s.groupby("outage_mean").E.mean()
    ax[1].plot(t.index.astype(str), t.values, marker="o", ms=3.5, color=col, label=lab)
ax[1].axhline(0.5, color="k", ls="--", lw=0.8)
ax[1].set_xlabel("Mean outage length (inspections; 0 = no outages)")
ax[1].set_ylim(0, 1.25); ax[1].set_title("(b) By mean outage length (mean over sensors)", fontsize=8.5)
ax[1].legend(fontsize=7, loc="lower left", frameon=False)
plt.tight_layout(); plt.savefig(OUT / "f58_evidence_missing_length.png", dpi=200); plt.close()

C = pd.read_csv(RES / "exp42_evidence_vs_reconstruction.csv")
st = pd.read_csv(RES / "exp42_evidence_vs_reconstruction_stats.csv").iloc[0]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
cols = {"AI4I-PMDI": "#c8553d", "C-MAPSS FD001": "#2a9d5c", "C-MAPSS FD002": "#7a4fb0"}
for (d, h), g in C.groupby(["dataset", "history"]):
    lab = f"{d} ({'normalised' if h == 'normalised' else h})"
    mk = "s" if h == "raw" and d == "C-MAPSS FD002" else "o"
    ax[0].scatter(g.R2.clip(-2, 1), g.E.clip(0, 2), s=9, alpha=0.55, color=cols[d], marker=mk, label=lab)
    ax[1].scatter(g.nMAE.clip(0, 2), g.E.clip(0, 2), s=9, alpha=0.55, color=cols[d], marker=mk)
for a in ax:
    a.axhline(0.5, color="k", ls="--", lw=0.8)
ax[0].axvline(0.5, color="grey", ls=":", lw=0.8)
ax[0].set_xlabel("Reconstruction R$^2$ of the last reading (clipped at -2)"); ax[0].set_ylabel("Evidence retention rate E (clipped at 2)")
ax[1].set_xlabel("Normalised MAE of the last reading (MAE / standard deviation)")
ax[0].set_title(f"(a) Spearman correlation {st.spearman_E_R2:.2f}", fontsize=8.5)
ax[1].set_title(f"(b) Spearman correlation {st.spearman_E_nMAE:.2f}", fontsize=8.5)
fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7.5, frameon=False, loc="lower center", ncol=4)
plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig(OUT / "f59_evidence_vs_reconstruction.png", dpi=200); plt.close()
print("ok")
