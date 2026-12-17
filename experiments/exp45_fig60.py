"""Redraw f60 from results/exp45_grid_summary.csv with one fixed colour per schedule (the main schedule of each dataset,
AI4I-PMDI realistic and C-MAPSS uniform, is drawn as 'main schedule' with solid/dotted/dashed lines for outage rates 0.3/0.1/0.5)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; G = pd.read_csv(ROOT / "results" / "exp45_grid_summary.csv")
FIG = ROOT.parent / "overleaf_git" / "figures" / "f60_missing_grid.png"
NAMES = {"ai4i": "AI4I-PMDI", "fd001": "C-MAPSS FD001", "fd002": "C-MAPSS FD002 (normalised)"}
MAIN = {"ai4i": "realistic", "fd001": "uniform", "fd002": "uniform"}
COL = {"main": "k", "uniform": "tab:gray", "A-heavy": "tab:blue", "C-heavy": "tab:orange", "rare-C": "tab:green", "round-robin": "tab:purple"}
LS = {0.3: "-", 0.1: ":", 0.5: "--"}
Ls = sorted(G.L.unique()); x = np.arange(len(Ls))
fig, ax = plt.subplots(2, 3, figsize=(13, 6.8)); handles = {}
for j, d in enumerate(("ai4i", "fd001", "fd002")):
    g = G[G.dataset == d]
    for (s, r), gg in g.groupby(["schedule", "rate"]):
        gg = gg.set_index("L").reindex(Ls); key = "main" if s == MAIN[d] else s
        lab = (f"main schedule, outage rate {r}" if key == "main" else f"{s}, outage rate 0.3")
        for i, col in ((0, "E_slow"), (1, "gain")):
            h, = ax[i, j].plot(x, gg[col], LS[r], color=COL[key], marker="o", ms=3, lw=1.2)
        ax[1, j].fill_between(x, gg.gain_lo, gg.gain_hi, color=COL[key], alpha=0.08)
        handles[lab] = h
    for i in (0, 1):
        ax[i, j].set_xticks(x); ax[i, j].set_xticklabels([str(int(v)) for v in Ls])
    ax[0, j].axhline(0.5, color="k", ls="--", lw=0.7); ax[1, j].axhline(0, color="k", lw=0.7)
    ax[0, j].set_ylim(0, 1.25); ax[0, j].set_title(NAMES[d], fontsize=10)
    ax[1, j].set_xlabel("Mean outage length (consecutive missed inspections)", fontsize=9)
ax[0, 0].set_ylabel("Evidence retention E\n(slow sensors; C-MAPSS: median)", fontsize=9)
ax[1, 0].set_ylabel("PR-AUC gain of AMA\nover current readings", fontsize=9)
order = sorted(handles, key=lambda k: (not k.startswith("main"), k))
fig.legend([handles[k] for k in order], order, loc="lower center", ncol=4, fontsize=8, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(FIG, dpi=200); print("saved", FIG)
