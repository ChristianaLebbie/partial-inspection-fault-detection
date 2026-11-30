"""Figure 2.x: qualitative position of the closest recent work and of this thesis (literature review).

The placement is qualitative (as stated in the caption); positions are the same as in the earlier version,
labels are placed so that none overlap.
Run:  python make_positioning.py      Out:  figures/diagrams/f27_positioning.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 10.5, "savefig.dpi": 250, "savefig.bbox": "tight"})
BLUE, ORANGE = "#2b6cb0", "#dd6b20"

# name, x, y, label offset in points (dx, dy), horizontal alignment
works = [
    ("Avoid missing (2025)",  0.073, 0.400, (6, -7), "left"),
    ("Two-stage PdM (2026)",  0.273, 0.419, (8, 0), "left"),
    ("AI4I-PMDI (2024)",      0.427, 0.459, (8, 0), "left"),
    ("MAEFF (2026)",          0.255, 0.319, (8, 0), "left"),
    ("MSIFFD (2025)",         0.183, 0.280, (-8, 0), "right"),
    ("Masked FDIA (2024)",    0.346, 0.219, (8, 0), "left"),
    ("MDFMR (2025)",          0.137, 0.199, (-8, 0), "right"),
    ("XGBoost-MICE (2025)",   0.110, 0.119, (8, 0), "left"),
    ("APN (2025)",            0.655, 0.119, (8, 0), "left"),
    ("GRU-D (2018)",          0.709, 0.180, (8, 0), "left"),
    ("GRUwE (2026)",          0.773, 0.249, (8, 0), "left"),
]

fig, ax = plt.subplots(figsize=(8.2, 4.7))
ax.axvline(0.5, color="#d9d9d9", lw=1.4, zorder=0)
ax.axhline(0.5, color="#d9d9d9", lw=1.4, zorder=0)
for name, x, y, (dx, dy), ha in works:
    ax.scatter([x], [y], s=55, color=BLUE, zorder=3)
    va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
    ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=10)
ax.scatter([0.745], [0.860], s=110, color=ORANGE, zorder=3)
ax.annotate("This thesis (AMA)", (0.745, 0.860), xytext=(9, 6), textcoords="offset points", ha="left", va="bottom",
            fontsize=10.5, color=ORANGE, weight="bold")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xticks([]); ax.set_yticks([])
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("Where the missing evidence comes from\n(same-time other sensors  →  the unit's own earlier readings)")
ax.set_ylabel("Missingness studied\n(random dropout  →  schedule hides\nthe fault's own sensors)")
fig.savefig(OUT / "f27_positioning.png", facecolor="white"); plt.close(fig)
print("written", OUT / "f27_positioning.png")
