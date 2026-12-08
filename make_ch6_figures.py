"""Chapter 6 figures (f61-f64). Numbers are the ones reported in Chapter 4 and Chapter 6 of the thesis.

Run:  python make_ch6_figures.py
Out:  figures/ch6/f61_headline.png, f62_recall.png, f63_answers.png, f64_future.png
"""
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "figures" / "ch6"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
GREY, BLUE, ORANGE, DARK = "#9aa3ad", "#2b6cb0", "#dd8a2e", "#2d3748"


def bars(ax, groups, series, colors, labels, fmt):
    n = len(series); w = 0.8 / n
    for k, (vals, c, lab) in enumerate(zip(series, colors, labels)):
        xs = [i + (k - (n - 1) / 2) * w for i in range(len(groups))]
        b = ax.bar(xs, vals, w * 0.95, color=c, label=lab, zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.012 * ax.get_ylim()[1], fmt(v), ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
    ax.yaxis.grid(True, color="#e2e8f0", zorder=0)


# f61: headline PR-AUC (gradient boosting; AI4I-PMDI realistic schedule; FD002 normalised within condition)
fig, ax = plt.subplots(figsize=(8, 4.3))
ax.set_ylim(0, 1.08)
groups = ["AI4I-PMDI\n(realistic schedule)", "C-MAPSS FD001", "C-MAPSS FD002\n(normalised within condition)"]
cur, ama, comp = [0.452, 0.910, 0.845], [0.582, 0.936, 0.926], [0.778, 0.947, 0.938]
bars(ax, groups, [cur, ama, comp], [GREY, BLUE, "#cbd5e0"],
     ["Current readings only", "AMA (current + last earlier reading)", "Complete data (reference)"], lambda v: f"{v:.3f}")
ax.set_ylabel("PR-AUC"); ax.legend(loc="upper left", frameon=False, fontsize=9.5)
ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
fig.savefig(OUT / "f61_headline.png"); plt.close(fig)

# f62: recall at 1 false alarm per 100 normal records, AI4I-PMDI realistic schedule
fig, ax = plt.subplots(figsize=(8, 4.3))
ax.set_ylim(0, 100)
groups = ["Hidden faults", "Visible faults", "All faults"]
bars(ax, groups, [[19.9, 81.0, 38.6], [44.9, 68.2, 50.3], [41.0, 78.5, 50.9]], [GREY, BLUE, ORANGE],
     ["Current readings only", "AMA", "Combined rule (either model alarms)"], lambda v: f"{v:.1f}%")
ax.set_ylabel("Faults caught (%)"); ax.legend(loc="upper right", frameon=False, fontsize=9.5)
ax.set_ylim(0, 108)
fig.savefig(OUT / "f62_recall.png"); plt.close(fig)


print("written to", OUT)
