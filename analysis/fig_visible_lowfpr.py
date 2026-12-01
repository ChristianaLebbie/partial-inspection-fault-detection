"""Figure for the visible-fault loss (supervisor point 2): low-false-alarm ROC behaviour of visible faults
against normal records, current readings only vs AMA, from the stored predictions (p2b_visible_loss.csv)."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "results" / "supervisor_nov" / "p2b_visible_loss.csv")
cols = ["TPR@FPR0.005", "TPR@FPR0.010", "TPR@FPR0.020", "TPR@FPR0.050"]
fpr = [0.5, 1, 2, 5]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "f45_visible_lowfpr.png"

fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
for model, color, marker in [("Current readings only", "#1f77b4", "o"), ("AMA", "#d62728", "s")]:
    g = d[d.model == model][cols] * 100
    m, lo, hi = g.mean(), g.min(), g.max()
    ax.plot(fpr, m.values, marker=marker, color=color, label=model)
    ax.fill_between(fpr, lo.values, hi.values, color=color, alpha=0.15, linewidth=0)
    for x, y in zip(fpr, m.values):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7 if model != "AMA" else -13),
                    ha="center", fontsize=8, color=color)
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks(fpr)
ax.set_xticklabels(["0.5%", "1%", "2%", "5%"])
ax.set_xlabel("False-alarm rate on normal records of the same fold")
ax.set_ylabel("Visible faults caught (%)")
ax.set_ylim(45, 100)
ax.grid(alpha=0.3)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(out)
print("saved", out)
print((d.groupby("model")[cols].mean() * 100).round(1))
