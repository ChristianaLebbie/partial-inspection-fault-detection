"""Concept diagrams of the thesis in one consistent style: a single light-blue colour family (light fill, deeper
blue title bars, mid-blue outlines and arrows), rounded boxes, dark grey Arial text.

Run:  python make_diagrams.py
Out:  figures/diagrams/*.png  (f21_structure, f22_strategies, f23_pipeline, f25_taxonomy, f31_design,
      f41_ama, f63_answers, f64_future)
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
TEXT = "#1f2937"                      # dark grey text
INK = "#3b7dc4"                       # outlines, arrows, connectors (mid blue)
FILL = "#f2f7fd"                      # box body (very light blue)
HEAD = "#cfe2f7"                      # title bars and emphasised boxes (light blue)
SOFT = "#e4eefa"                      # wide summary boxes
PANEL = "#9cc0e8"                     # dashed group panels
ACCENT = INK
plt.rcParams.update({"font.family": "Arial", "savefig.dpi": 250, "text.color": TEXT})
LW = 1.2
RADIUS = 0.07


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_axis_off()
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white"); plt.close(fig)


def box(ax, x, y, w, h, title=None, body=None, fs=10, hh=0.34, fill=FILL, head=HEAD, lw=LW,
        ec=INK, bold_body=False, align="center", dashed=False):
    """Rounded box with an optional light-blue title bar on top and body text below. (x, y) is the lower-left corner."""
    ls = (0, (4, 3)) if dashed else "-"
    shape = dict(boxstyle=f"round,pad=0,rounding_size={RADIUS}")
    body_patch = FancyBboxPatch((x, y), w, h, fc=fill, ec="none", zorder=2, **shape)
    ax.add_patch(body_patch)
    ax.add_patch(FancyBboxPatch((x, y), w, h, fc="none", ec=ec, lw=lw, ls=ls, zorder=3.5, **shape))
    if title and body is not None:
        bar = Rectangle((x, y + h - hh), w, hh, fc=head, ec="none", zorder=2.5)
        ax.add_patch(bar); bar.set_clip_path(body_patch)
        ax.plot([x, x + w], [y + h - hh] * 2, color=ec, lw=lw * 0.8, zorder=3)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=fs + 1, weight="bold", zorder=4)
        if align == "left":
            ax.text(x + 0.12, y + h - hh - 0.12, body, ha="left", va="top", fontsize=fs, zorder=4, linespacing=1.4)
        else:
            ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center", fontsize=fs, zorder=4,
                    linespacing=1.3, weight="bold" if bold_body else "normal")
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs + 1, weight="bold", zorder=4,
                linespacing=1.25)


def arrow(ax, p, q, color=INK, lw=LW, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=5))


def line(ax, xs, ys, lw=LW, color=INK):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", zorder=1)


# ---------------------------------------------------------------- f21: structure of the literature review
fig, ax = canvas(9.0, 4.6)
top = [("2.2", "Predictive\nmaintenance"), ("2.3", "Fault identification\non sensor data"), ("2.4", "Missing sensor\ndata")]
W, H, y0 = 2.5, 0.95, 3.45
xs = [0.35, 3.25, 6.15]
for (n, t), x in zip(top, xs):
    box(ax, x, y0, W, H, f"Section {n}", t, fs=9.5, hh=0.3)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(ax, (a + W, y0 + (H - 0.3) / 2), (b, y0 + (H - 0.3) / 2))
mid = [("2.5", "Handling missing\nvalues"), ("2.6", "Missing channels in\nfault diagnosis"),
       ("2.7", "Using history:\nsequence models"), ("2.8", "Benchmarks\nand datasets")]
W2, y1 = 1.9, 1.85
xs2 = [0.35 + i * (W2 + 0.28) for i in range(4)]
bus = y1 + H + 0.25
line(ax, [3.25 + W / 2] * 2, [y0, bus])
line(ax, [xs2[0] + W2 / 2, xs2[-1] + W2 / 2], [bus, bus])
for (n, t), x in zip(mid, xs2):
    arrow(ax, (x + W2 / 2, bus), (x + W2 / 2, y1 + H))
    box(ax, x, y1, W2, H, f"Section {n}", t, fs=9.5, hh=0.3)
bus2 = y1 - 0.3
line(ax, [xs2[0] + W2 / 2, xs2[-1] + W2 / 2], [bus2, bus2])
for x in xs2:
    line(ax, [x + W2 / 2] * 2, [y1, bus2])
gx, gw = 2.9, 3.2
arrow(ax, (4.5, bus2), (4.5, 0.95))
box(ax, gx, 0.25, gw, 0.7, "Section 2.9  Research gap", None, fs=10.5, fill=HEAD, lw=1.8)
save(fig, "f21_structure")

# ---------------------------------------------------------------- f22: maintenance strategies
fig, ax = canvas(9.0, 2.9)
items = [("Reactive", "repair after\nfailure"), ("Preventive", "fixed intervals\n(time or usage)"),
         ("Condition-based", "act when a measured\ncondition crosses\na limit"),
         ("Predictive", "models estimate the\ncurrent or future\nstate")]
W, H, y = 1.85, 1.55, 1.1
xs = [0.25 + i * (W + 0.42) for i in range(4)]
for (t, b), x in zip(items, xs):
    box(ax, x, y, W, H, t, b, fs=9.5, hh=0.36)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(ax, (a + W, y + (H - 0.36) / 2), (b, y + (H - 0.36) / 2))
arrow(ax, (0.25, 0.65), (xs[-1] + W, 0.65), lw=1.6)
ax.text((0.25 + xs[-1] + W) / 2, 0.38, "more data and sensing needed  ·  fewer unplanned stops",
        ha="center", va="center", fontsize=9.5, style="italic")
save(fig, "f22_strategies")

# ---------------------------------------------------------------- f23: where readings go missing
fig, ax = canvas(9.0, 2.7)
stages = ["Sensors and\ninspections", "Data link /\nwireless network", "Gateway\n(edge)", "Storage and\nmodel",
          "Maintenance\ndecision"]
causes = ["sensor fault,\nbattery saving,\npartial rounds", "packet loss,\noutages", "buffer overflow,\nclock errors",
          "joins, format\nchanges", None]
W, H, y = 1.5, 0.85, 1.65
xs = [0.2 + i * (W + 0.32) for i in range(5)]
for i, (s, c, x) in enumerate(zip(stages, causes, xs)):
    box(ax, x, y, W, H, s, None, fs=9.5, fill=HEAD if i == 4 else FILL)
    if i < 4:
        arrow(ax, (x + W, y + H / 2), (xs[i + 1], y + H / 2))
    if c:
        box(ax, x + 0.1, 0.15, W - 0.2, 0.85, None, None, dashed=True)
        ax.text(x + W / 2, 0.575, c, ha="center", va="center", fontsize=8.8, style="italic", linespacing=1.25)
        arrow(ax, (x + W / 2, 1.0), (x + W / 2, y))
ax.text(xs[4] + W / 2, 0.575, "readings lost\nupstream reach\nthe model as gaps", ha="center", va="center",
        fontsize=8.8, linespacing=1.25)
save(fig, "f23_pipeline")

# ---------------------------------------------------------------- f25: taxonomy of approaches
fig, ax = canvas(9.4, 3.9)
fam = [("Delete", "drop records\nor sensors", "complete-case\nanalysis"),
       ("Impute", "fill in values", "mean or median,\nMICE, deep\nimputation"),
       ("Model with\nmissingness", "native routing,\nflags, avoidance", "trees with native\nhandling; missing-\naware models"),
       ("Reconstruct\nfrom channels", "same-time\nco-observed sensors", "recovery networks,\nprompts, expert\nfusion, masking"),
       ("Use history", "earlier readings\nof the same unit", "LOCF, windows,\nGRU-D, irregular-\nseries models")]
W, H, y = 1.7, 2.05, 0.55
xs = [0.15 + i * (W + 0.15) for i in range(5)]
box(ax, 3.2, 3.2, 3.0, 0.5, "Handling missing readings", None, fs=10.5, fill=HEAD)
bus = 2.95
line(ax, [4.7, 4.7], [3.2, bus])
line(ax, [xs[0] + W / 2, xs[-1] + W / 2], [bus, bus])
for i, ((t, d, e), x) in enumerate(zip(fam, xs)):
    last = i == 4
    arrow(ax, (x + W / 2, bus), (x + W / 2, y + H))
    hh = 0.5
    box(ax, x, y, W, H, " ", "", fs=9.5, hh=hh, lw=2.2 if last else LW, head=PANEL if last else HEAD)
    ax.text(x + W / 2, y + H - hh / 2, t, ha="center", va="center", fontsize=10, weight="bold", zorder=4, linespacing=1.1)
    ax.text(x + W / 2, y + H - hh - 0.3, d, ha="center", va="center", fontsize=9, zorder=4, linespacing=1.25)
    ax.plot([x + 0.15, x + W - 0.15], [y + 0.88, y + 0.88], color=PANEL, lw=0.8, ls=(0, (3, 2)), zorder=4)
    ax.text(x + W / 2, y + 0.45, e, ha="center", va="center", fontsize=8.5, style="italic", zorder=4, linespacing=1.25)
ax.text(xs[-1] + W / 2, 0.36, "this thesis (AMA)", ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
save(fig, "f25_taxonomy")

# ---------------------------------------------------------------- f31: research design
fig, ax = canvas(9.0, 4.4)
W, H = 2.6, 1.45
xs = [0.2, 3.2, 6.2]
yt, yb = 2.75, 0.3
Hb = 1.75
box(ax, xs[0], yt, W, H, "Problem", "inspections measure only some\nsensors and may miss the\nevidence of a fault", fs=9.3)
box(ax, xs[1], yt, W, H, "RQ1  (Chapter 4)", "can a machine's earlier readings\nidentify faults the current\ninspection cannot see?", fs=9.3)
box(ax, xs[2], yt, W, H, "RQ2  (Chapter 5)", "when can that history\nbe trusted?", fs=9.3)
box(ax, xs[0], yb, W, Hb, "Data", "AI4I 2020 / AI4I-PMDI (synthetic)\nC-MAPSS FD001, FD002 (simulated)\nMetroPT-3 (real compressor)\nSCANIA Component X (real fleet)", fs=9.3)
box(ax, xs[1], yb, W, Hb, "Method", "simulated inspection schedules\nAMA: current readings +\nlast earlier readings\nfive classifiers, GRU-D", fs=9.3)
box(ax, xs[2], yb, W, Hb, "Evaluation", "cross-validation grouped by machine\nPR-AUC, recall at a fixed\nfalse-alarm rate\npaired bootstrap, stress tests", fs=9.3)
for row_y, hgt in ((yt, H), (yb, Hb)):
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + W, row_y + (hgt - 0.34) / 2), (b, row_y + (hgt - 0.34) / 2))
arrow(ax, (xs[1] + W / 2, yb + Hb), (xs[1] + W / 2, yt))
arrow(ax, (xs[2] + W / 2, yb + Hb), (xs[2] + W / 2, yt))
save(fig, "f31_design")

# ---------------------------------------------------------------- f41: the AMA representation
fig, ax = canvas(9.0, 3.0)
box(ax, 0.2, 1.65, 2.1, 1.15, "Inspection t", "sensors measured now;\nothers left missing", fs=9.3)
box(ax, 0.2, 0.2, 2.1, 1.15, "Machine history", "readings of the same\nmachine strictly before t", fs=9.3)
box(ax, 3.0, 0.55, 2.4, 1.9, "AMA inputs", "current readings\n(missing kept as missing)\n+\nlast earlier reading\nof each sensor", fs=9.3,
    lw=2.0)
box(ax, 6.0, 0.8, 1.6, 1.4, "Classifier", "any tabular\nclassifier", fs=9.3)
box(ax, 8.0, 1.0, 0.85, 1.0, "Output", "fault /\nnormal", fs=9.0, hh=0.32)
arrow(ax, (2.3, 2.15), (3.0, 1.85)); arrow(ax, (2.3, 0.75), (3.0, 1.05))
arrow(ax, (5.4, 1.33), (6.0, 1.33)); arrow(ax, (7.6, 1.33), (8.0, 1.33))
save(fig, "f41_ama")

# ---------------------------------------------------------------- f63: answers to the research questions
fig, ax = canvas(9.0, 4.45)
rq1 = ("• Yes, for faults in slowly changing quantities,\n  and only when the model is told which\n  readings are old.\n"
       "• AI4I-PMDI: hidden faults caught 19.9% to 44.9%\n  at 1 false alarm per 100; PR-AUC 0.452 to 0.582.\n"
       "• Holds for five classifiers, tuned settings\n  and C-MAPSS.\n"
       "• No clear advantage over LOCF with indicators:\n  the value lies in the history, not in AMA's form.\n"
       "• Real data: alarms later on MetroPT-3; no\n  significant gain on the truck fleet.")
rq2 = ("• When it is the machine's own: other machines'\n  history did not help in any test.\n"
       "• When it is recent and the quantity changes\n  slowly (temperatures, wear; not speed or torque).\n"
       "• When readings are compared within the same\n  operating condition.\n"
       "• Judge an old reading by the fault evidence it\n  keeps, not by R² (FD002: R² about 0.18,\n  95–99% of evidence kept).\n"
       "• This check is offline, one sensor at a time.")
box(ax, 0.15, 1.75, 4.25, 2.6, "RQ1   Can a machine's own earlier readings identify hidden faults?".replace("   ", "  ").replace(
    "Can a machine's own earlier readings identify hidden faults?", "Can earlier readings identify hidden faults?"), rq1,
    fs=9.2, hh=0.42, align="left")
box(ax, 4.6, 1.75, 4.25, 2.6, "RQ2  When can that history be trusted?", rq2, fs=9.2, hh=0.42, align="left")
practice = ("• Keep the last reading of every sensor for every machine and give it to the model next to the current readings.\n"
            "• Do not fill gaps silently: the model must know which values are fresh.\n"
            "• Normalize within operating mode, and use history mainly for slowly changing quantities.\n"
            "• Check reliability offline on a short period of complete measurements before relying on history.")
box(ax, 0.15, 0.1, 8.7, 1.35, "In practice", practice, fs=9.2, hh=0.36, align="left", fill=SOFT)
arrow(ax, (2.275, 1.75), (2.275, 1.45)); arrow(ax, (6.725, 1.75), (6.725, 1.45))
save(fig, "f63_answers")

# ---------------------------------------------------------------- f64: directions for future work
fig, ax = canvas(9.0, 4.6)
cx, cy, cw, chh = 3.35, 1.95, 2.3, 0.8
box(ax, cx, cy, cw, chh, "This thesis:\nAMA + reliability assessment", None, fs=10, fill=HEAD, lw=2.0)
W, H = 2.75, 1.25
dirs = [("Real inspection rounds", "does the gain hold when the\nschedule depends on the\nmachine's state?", (0.15, 3.2)),
        ("High-rate signals", "vibration features from portable\ninstruments treated as\ninspection readings", (3.125, 3.2)),
        ("Richer history", "trends or several earlier\nreadings: can slow degradation\nbe captured as well as by GRU-D?", (6.1, 3.2)),
        ("Other models", "tabular foundation and newer\nrecurrent models (TabPFN so far\ntested on AI4I-PMDI only)", (0.9, 0.2)),
        ("Schedule design", "use reliability horizons to\nchoose which sensors to read\nat each visit", (5.35, 0.2))]
for t, b, (x, y) in dirs:
    box(ax, x, y, W, H, t, b, fs=9.2, hh=0.34)
    top = y > cy
    sx = min(max(x + W / 2, cx + 0.25), cx + cw - 0.25)
    arrow(ax, (sx, cy + chh if top else cy), (x + W / 2, y if top else y + H))
save(fig, "f64_future")


# ---------------------------------------------------------------- f13: research framework (Chapter 1)
def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc="#fafcff", ec=PANEL,
                                lw=1.3, ls=(0, (5, 3)), zorder=1))
    ax.text(x + 0.12, y + h - 0.12, title, ha="left", va="top", fontsize=11.5, weight="bold")


def elbow(ax, pts, dashed=False):
    """Polyline through pts with an arrowhead on the last segment."""
    ls = (0, (4, 3)) if dashed else "-"
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=INK, lw=LW, ls=ls, zorder=5, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], ls=ls)


fig, ax = canvas(10.0, 6.4)
PY, PH = 1.35, 4.85
panel(ax, 0.15, PY, 2.85, PH, "Inspection records")
panel(ax, 3.2, PY, 2.95, PH, "Proposed representation (AMA)")
panel(ax, 6.35, 3.85, 3.5, 2.35, "RQ1, RQ2  |  Chapter 4")
panel(ax, 6.35, PY, 3.5, 2.35, "RQ3  |  Chapter 5")

# inspection records: which sensor groups each inspection measured
rows = [("T", "100100"), ("S", "110110"), ("L", "011011"), ("W", "001001")]
cols = [0.85 + 0.33 * i for i in range(6)]
for r, (lab, pat) in enumerate(rows):
    yy = 5.55 - 0.25 * r
    ax.text(0.5, yy, lab, ha="center", va="center", fontsize=9)
    for c, bit in zip(cols, pat):
        ax.scatter([c], [yy], s=70, facecolor=INK if bit == "1" else "white", edgecolor=INK, lw=1.0, zorder=4)
for c, g in zip(cols, "ABCABC"):
    ax.text(c, 4.55, g, ha="center", va="center", fontsize=9)
ax.text(1.575, 4.3, "each inspection measures one sensor group", ha="center", va="center", fontsize=8.5, style="italic")
box(ax, 0.35, 2.75, 2.45, 1.3, "Datasets", "AI4I 2020 / AI4I-PMDI (synthetic)\nC-MAPSS FD001, FD002 (simulated)\n"
    "MetroPT-3 (real compressor)\nSCANIA Component X (real fleet)", fs=8.2, hh=0.3)
arrow(ax, (1.575, 2.75), (1.575, 2.45))
box(ax, 0.35, 1.5, 2.45, 0.95, "Inspection schedules", "S0, S1, S2 and the published one;\nhidden vs visible faults",
    fs=8.2, hh=0.3)

# AMA
box(ax, 3.35, 4.5, 1.15, 1.25, "Current", "readings as\ntaken; unmeasured\nsensors left\nmissing", fs=8.0, hh=0.3)
box(ax, 4.85, 4.5, 1.15, 1.25, "History", "last earlier\nreading of each\nsensor, same\nmachine", fs=8.0, hh=0.3)
ax.text(4.675, 4.95, "+", ha="center", va="center", fontsize=16, weight="bold")
box(ax, 3.35, 3.55, 2.65, 0.7, "AMA input vector", "both kept as separate inputs", fs=8.2, hh=0.3)
arrow(ax, (3.925, 4.5), (3.925, 4.25)); arrow(ax, (5.425, 4.5), (5.425, 4.25))
box(ax, 3.35, 2.55, 2.65, 0.7, "Condition normalization", "within operating condition (FD002)", fs=8.2, hh=0.3)
arrow(ax, (4.675, 3.55), (4.675, 3.25))
box(ax, 3.35, 1.5, 2.65, 0.8, "Any classifier", "XGBoost and four others;\nGRU-D and TabPFN comparisons", fs=8.2, hh=0.3)
arrow(ax, (4.675, 2.55), (4.675, 2.3))
elbow(ax, [(2.8, 1.97), (3.08, 1.97), (3.08, 5.0), (3.35, 5.0)])

# RQ1 and RQ2
box(ax, 6.5, 4.85, 1.6, 0.9, "RQ1: evaluation", "schedule changed,\nrecords fixed", fs=8.2, hh=0.3)
box(ax, 8.15, 4.85, 1.55, 0.9, "RQ2: value", "history vs LOCF,\nindicators, GRU-D", fs=8.2, hh=0.3)
box(ax, 6.5, 3.95, 3.2, 0.75, "Gains, costs, three kinds of data", "hidden vs visible faults; alarms; real compressor, fleet",
    fs=8.2, hh=0.3)
box(ax, 6.5, 2.4, 1.6, 0.9, "Reconstruction", "R² by sensor\nand age", fs=8.2, hh=0.3)
box(ax, 8.15, 2.4, 1.55, 0.9, "Diagnostic value", "evidence kept\nby old readings", fs=8.2, hh=0.3)
box(ax, 6.5, 1.45, 3.2, 0.8, "Selection rule and stress tests", "evidence gate fixed on training data;\noutages, schedule and condition changes", fs=8.2, hh=0.3)
ax.plot([6.0, 6.24, 6.24], [1.9, 1.9, 5.0], color=INK, lw=LW, zorder=5, solid_capstyle="butt")
arrow(ax, (6.24, 5.0), (6.35, 5.0)); arrow(ax, (6.24, 2.6), (6.35, 2.6))

# evaluation protocol and outcome
box(ax, 0.15, 0.45, 6.0, 0.65, "Evaluation protocol: 5-fold CV grouped by machine  ·  PR-AUC and recall at a fixed\n"
    "false-alarm rate  ·  thresholds fixed on training data  ·  paired bootstrap", None, fs=8.2, fill=SOFT)
box(ax, 6.35, 0.45, 3.5, 0.65, "Outcome: value and limits of history;\na rule for which history to keep", None, fs=8.5,
    fill=HEAD)
elbow(ax, [(3.15, 1.35), (3.15, 1.1)], dashed=True)
arrow(ax, (8.1, 1.35), (8.1, 1.1))

# legend
ly = 0.18
ax.plot([0.3, 0.75], [ly, ly], color=INK, lw=LW); ax.text(0.85, ly, "data flow", va="center", fontsize=8.5)
ax.plot([2.0, 2.45], [ly, ly], color=INK, lw=LW, ls=(0, (4, 3))); ax.text(2.55, ly, "applies to all experiments", va="center", fontsize=8.5)
ax.scatter([4.85], [ly], s=60, facecolor=INK, edgecolor=INK); ax.text(5.0, ly, "sensor measured", va="center", fontsize=8.5)
ax.scatter([6.5], [ly], s=60, facecolor="white", edgecolor=INK); ax.text(6.65, ly, "sensor not measured", va="center", fontsize=8.5)
save(fig, "f13_framework")

# ---------------------------------------------------------------- f14: structure of the thesis (Chapter 1)
chapters = [
    ("Introduction", ["Background", "Motivation", "Problem\nstatement", "Research questions\nand objectives", "Contributions"], "bus"),
    ("Literature Review", ["Predictive\nmaintenance", "ML for fault\nidentification", "Missing sensor\ndata",
                           "Missing channels in\nfault diagnosis", "Sequence models\nand benchmarks"], "bus"),
    ("Research Methodology", ["Datasets: AI4I-PMDI,\nC-MAPSS, MetroPT-3,\nSCANIA", "Simulated\ninspection schedules",
                              "History\nrepresentations (AMA)", "Classifiers and\nevaluation protocol"], "chain"),
    ("History-Informed Fault Identification (RQ1, RQ2)", ["RQ1: benchmark\nhides the problem", "Standard missing-\nvalue methods",
                                                     "RQ2: value of\nhistory and costs", "History or\nrepresentation?",
                                                     "C-MAPSS, MetroPT-3,\nSCANIA, CARE"], "bus"),
    ("Reliability Assessment of Historical Information (RQ3)", ["Reconstruction\ncriterion (R²)", "Diagnostic value\n(evidence kept)",
                                                                "Own and recent\nhistory", "Outages, schedules,\nconditions",
                                                                "Selection rule\n(evidence gate)"], "bus"),
    ("Conclusion", ["Answers to the\nresearch questions", "Contributions\nand implications", "Limitations and\nfuture directions"], "bus"),
]
CW, CH = 9.6, 10.8
fig, ax = canvas(CW, CH)
RH, GAP = 1.5, 0.3
for i, (title, items, kind) in enumerate(chapters):
    y0 = CH - 0.15 - (i + 1) * RH - i * GAP
    ax.add_patch(FancyBboxPatch((0.15, y0), CW - 0.3, RH, boxstyle="round,pad=0,rounding_size=0.1", fc="#fafcff",
                                ec=PANEL, lw=1.3, zorder=1))
    box(ax, 0.3, y0 + 0.15, 0.95, RH - 0.3, None, None, fill=HEAD)
    ax.text(0.775, y0 + RH - 0.38, f"Chapter {i + 1}", ha="center", va="center", fontsize=8.5, weight="bold", zorder=5)
    ax.text(0.775, y0 + 0.55, str(i + 1), ha="center", va="center", fontsize=22, weight="bold", color=INK, zorder=5)
    x0, x1 = 1.45, CW - 0.3
    ax.text((x0 + x1) / 2, y0 + RH - 0.22, title, ha="center", va="center", fontsize=11.5, weight="bold", zorder=5)
    n = len(items); g = 0.22 if kind == "chain" else 0.15
    w = (x1 - x0 - g * (n - 1)) / n; by, bh = y0 + 0.15, 0.62
    xs = [x0 + k * (w + g) for k in range(n)]
    for it, x in zip(items, xs):
        box(ax, x, by, w, bh, None, None)
        ax.text(x + w / 2, by + bh / 2, it, ha="center", va="center", fontsize=9, zorder=5, linespacing=1.2)
    if kind == "chain":
        for a, b in zip(xs[:-1], xs[1:]):
            arrow(ax, (a + w, by + bh / 2), (b, by + bh / 2))
    else:
        bus = by + bh + 0.17
        line(ax, [(x0 + x1) / 2] * 2, [y0 + RH - 0.36, bus])
        line(ax, [xs[0] + w / 2, xs[-1] + w / 2], [bus, bus])
        for x in xs:
            line(ax, [x + w / 2] * 2, [bus, by + bh])
    if i < len(chapters) - 1:
        arrow(ax, (CW / 2, y0), (CW / 2, y0 - GAP))
save(fig, "f14_structure")
print("written to", OUT)
