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


def box(ax, x, y, w, h, title, body, color, wrap=46, fs=9.6, off=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=color + "14", ec=color, lw=1.6))
    ax.text(x + 0.02, y + h - 0.03, title, fontsize=fs + 1.4, weight="bold", color=color, va="top")
    lines = []
    for item in body:
        w_ = textwrap.wrap(item, wrap)
        lines += ["• " + w_[0]] + ["   " + t for t in w_[1:]]
    ax.text(x + 0.02, y + h - off, "\n".join(lines), fontsize=fs, va="top", color=DARK, linespacing=1.35)


# f63: answers to the research questions
fig, ax = plt.subplots(figsize=(10, 6.3)); ax.set_axis_off(); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.01, 1.0)
box(ax, 0.00, 0.30, 0.485, 0.69, "RQ1  Can a machine's own earlier\n          readings identify hidden faults?", [
    "Yes, for faults in slowly changing quantities, and only when the model is told which readings are old.",
    "AI4I-PMDI: hidden faults caught 19.9% to 44.9% at 1 false alarm per 100; PR-AUC 0.452 to 0.582.",
    "Holds for five classifiers, tuned settings and C-MAPSS.",
    "No clear advantage over LOCF with indicators: the value lies in the history, not in AMA's form.",
    "Real data: alarms later on MetroPT-3; no significant gain on the truck fleet."], BLUE)
box(ax, 0.515, 0.30, 0.485, 0.69, "RQ2  When can that historical\n          information be trusted?", [
    "When it is the machine's own: other machines' history did not help in any test.",
    "When it is recent, and the quantity changes slowly (temperatures, wear; not speed or torque).",
    "When readings are compared within the same operating condition.",
    "Judge an old reading by the fault evidence it keeps, not by R² (FD002: R² about 0.18, 95-99% of evidence kept).",
    "This check is offline, one sensor at a time."], ORANGE)
box(ax, 0.00, 0.0, 1.0, 0.25, "In practice", [
    "Keep the last reading of every sensor for every machine and give it to the model next to the current readings.",
    "Do not fill gaps silently: the model must know which values are fresh.",
    "Normalise within operating mode, and use history mainly for slowly changing quantities.",
    "Check reliability offline on a short period of complete measurements before relying on history."], "#38a169", wrap=110, off=0.075)
for x in (0.24, 0.76):
    ax.add_patch(FancyArrowPatch((x, 0.295), (x, 0.258), arrowstyle="-|>", mutation_scale=16, color=DARK))
fig.savefig(OUT / "f63_answers.png"); plt.close(fig)

# f64: directions for future work
fig, ax = plt.subplots(figsize=(12, 6.4)); ax.set_axis_off(); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.0)
cx, cy, cw, ch = 0.39, 0.42, 0.22, 0.16
ax.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.012,rounding_size=0.03", fc=DARK, ec=DARK))
ax.text(cx + cw / 2, cy + ch / 2, "This thesis\nAMA + reliability\nassessment", ha="center", va="center",
        color="white", fontsize=12, weight="bold")
W, H = 0.29, 0.25
dirs = [("Real inspection rounds", "Does the gain hold when the schedule depends on the machine's state?", (0.01, 0.73)),
        ("High-rate signals", "Vibration features from portable instruments treated as inspection readings.", (0.355, 0.73)),
        ("Richer history", "Trends or several earlier readings: can slow degradation be captured as well as by GRU-D?", (0.70, 0.73)),
        ("Other models", "Tabular foundation and newer recurrent models (TabPFN so far tested on AI4I-PMDI only).", (0.12, 0.01)),
        ("Schedule design", "Use reliability horizons to choose which sensors to read at each visit.", (0.59, 0.01))]
colors = [BLUE, "#c53030", ORANGE, "#38a169", "#805ad5"]
for (t, q, (x, y)), c in zip(dirs, colors):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.012,rounding_size=0.02", fc=c + "14", ec=c, lw=1.6))
    ax.text(x + 0.015, y + H - 0.035, t, fontsize=12, weight="bold", color=c, va="top")
    ax.text(x + 0.015, y + H - 0.10, "\n".join(textwrap.wrap(q, 33)), fontsize=10, color=DARK, va="top", linespacing=1.35)
    top = y > 0.5
    start = (min(max(x + W / 2, cx + 0.02), cx + cw - 0.02), cy + ch if top else cy)
    end = (x + W / 2, y if top else y + H)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, color=c, lw=1.5, shrinkA=3, shrinkB=5))
fig.savefig(OUT / "f64_future.png"); plt.close(fig)
print("written to", OUT)
