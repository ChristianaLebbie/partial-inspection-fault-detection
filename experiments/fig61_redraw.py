"""Redraw f61 (gain by age of the replacing readings) from results/exp45_gain_by_age.csv, with the plotting code of exp45_summary.py."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; GA = pd.read_csv(ROOT / "results" / "exp45_gain_by_age.csv")
FIGDIR = ROOT.parent / "overleaf_git" / "figures"
AGE_BINS = [(1, 1), (2, 3), (4, 6), (7, 10), (11, 20), (21, 40), (41, 80), (81, 160), (161, 10**9)]
LAB = lambda lo, hi: f"{lo}-{hi}" if hi < 10**8 else f">{lo - 1}"
NAMES = {"ai4i": "AI4I-PMDI", "fd001": "C-MAPSS FD001", "fd002": "C-MAPSS FD002 (normalised)"}
fig, ax = plt.subplots(figsize=(7, 3.6))
for d, g in GA.dropna(subset=["gain"]).groupby("dataset"):
    order = [LAB(lo, hi) for lo, hi in AGE_BINS]; x = np.array([order.index(a) for a in g.age])
    ax.plot(x, g.gain, marker="o", label=NAMES[d]); ax.fill_between(x, g.lo, g.hi, alpha=0.15)
order = [LAB(lo, hi) for lo, hi in AGE_BINS]
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, fontsize=8)
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("Mean age of the readings that replace the missing ones (inspections)")
ax.set_ylabel("PR-AUC gain of AMA over current"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIGDIR / "f61_gain_by_age.png", dpi=200); plt.close()
