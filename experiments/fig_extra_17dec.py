"""Extra figures added 17 Dec 2026: fault composition (pie), age of the readings that replace missing ones (histogram),
partly vs fully hidden recall (bars). Data: computed from the datasets and schedules; recall values from Section 4.6 of the thesis."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from pfi.data import load_ai4i, load_cmapss
from pfi.schedules import ai4i_realistic, random_mix, apply_schedule, hidden_mask, visible_mask
from pfi.history import past_features
OUT = "../overleaf_git/figures/"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# ---------- counts and ages
ai = load_ai4i(); rev = ai.meta["revealing"]
GR = ai.groups
cnt = {"part": [], "full": [], "vis": [], "rand": []}
ages = {"AI4I-PMDI (realistic)": [], "C-MAPSS FD001 (uniform)": [], "C-MAPSS FD002 (uniform)": []}
for s in range(5):
    sch = ai4i_realistic(ai, s); h = hidden_mask(ai, sch); v = visible_mask(ai, sch)
    causal = {"HDF": {"air", "proc", "rpm"}, "PWF": {"rpm", "torque"}, "OSF": {"torque", "wear"}, "TWF": {"wear"}}  # causal sensors of each rule (Table 4.1)
    full = np.array([hh and len(causal[m] & set(GR[c])) == 0 for hh, m, c in zip(h, ai.meta["mode"], sch)])
    cnt["part"].append((h & ~full).sum()); cnt["full"].append(full.sum()); cnt["vis"].append(v.sum())
    cnt["rand"].append(((ai.y == 1) & ~h & ~v).sum())
    Xo = apply_schedule(ai.X, sch, GR); P = past_features(Xo, ai.unit, ai.order, stats=("stale",))
    st = P.to_numpy()[Xo.isna().to_numpy()]; ages["AI4I-PMDI (realistic)"] += list(st[~np.isnan(st)])
for fd in ["FD001", "FD002"]:
    ds = load_cmapss(fd)
    for s in range(3):
        sch = random_mix(ds, s); Xo = apply_schedule(ds.X, sch, ds.groups)
        P = past_features(Xo, ds.unit, ds.order, stats=("stale",))
        st = P.to_numpy()[Xo.isna().to_numpy()]; ages[f"C-MAPSS {fd} (uniform)"] += list(st[~np.isnan(st)])
m = {k: np.mean(v) for k, v in cnt.items()}; print("fault composition (mean of 5 seeds):", m, "total", sum(m.values()))
for k, a in ages.items():
    a = np.array(a); print(k, "n", len(a), "share age 1:", round((a == 1).mean(), 3), "<=3:", round((a <= 3).mean(), 3), "median", np.median(a), ">10:", round((a > 10).mean(), 4))

# ---------- pie
fig, ax = plt.subplots(figsize=(6.2, 4.2))
vals = [120.6, 97.2, 111.2, 19.0]  # means over the five schedules of the Chapter 4 experiments (Section 4.6); recomputed with other seeds above
lab = ["Partly hidden", "Fully hidden", "Visible", "Random (no causal sensor)"]
col = ["#e8a33d", "#c0392b", "#2e86c1", "#9e9e9e"]
w, t, at = ax.pie(vals, labels=[f"{l}\n{v:.1f}" for l, v in zip(lab, vals)], colors=col, startangle=90,
                  autopct="%1.0f%%", pctdistance=0.72, wedgeprops=dict(width=0.5, edgecolor="white"), textprops=dict(fontsize=10))
for a in at: a.set_color("white"); a.set_fontweight("bold")
ax.text(0, 0, f"{sum(vals):.0f}\nfaults", ha="center", va="center", fontsize=12, fontweight="bold")
ax.set_aspect("equal"); plt.tight_layout(); plt.savefig(OUT + "f48_fault_composition.png", dpi=200); plt.close()

# ---------- histogram of ages
bins = [1, 2, 3, 4, 6, 11, 21, 41, 1000]; names = ["1", "2", "3", "4-5", "6-10", "11-20", "21-40", ">40"]
fig, ax = plt.subplots(figsize=(8, 3.8)); wbar = 0.27
for i, (k, a) in enumerate(ages.items()):
    h, _ = np.histogram(np.array(a), bins=bins); h = 100 * h / h.sum()
    ax.bar(np.arange(len(names)) + (i - 1) * wbar, h, wbar, label=k, color=["#2e86c1", "#e67e22", "#27ae60"][i])
ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
ax.set_xlabel("Age of the reading that stands in for a missing one (inspections)"); ax.set_ylabel("Share of missing readings (%)")
ax.legend(frameon=False); ax.grid(axis="y", alpha=0.3); plt.tight_layout(); plt.savefig(OUT + "f57_age_histogram.png", dpi=200); plt.close()

# ---------- partly vs fully hidden recall (values reported in Section 4.6, 5 schedules, 1 FA per 100)
fig, ax = plt.subplots(figsize=(6.6, 3.8))
grp = ["Partly hidden", "Fully hidden", "Visible"]; cur = [32.4, 4.3, 81.0]; ama = [61.0, 24.8, 68.2]; locf = [59.4, 23.2, 70.2]
x = np.arange(3); wb = 0.26
for i, (v, l, c) in enumerate([(cur, "Current readings only", "#9e9e9e"), (locf, "LOCF + indicators", "#7fb3d5"), (ama, "AMA", "#1f618d")]):
    b = ax.bar(x + (i - 1) * wb, v, wb, label=l, color=c)
    for r, val in zip(b, v): ax.text(r.get_x() + r.get_width() / 2, val + 1, f"{val:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(grp); ax.set_ylabel("Faults caught (%)"); ax.set_ylim(0, 95)
ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(OUT + "f46_hidden_split.png", dpi=200); plt.close()
