"""LaTeX tables of exp45 for the thesis (run after exp45_summary.py).
Out: results/exp45_tables.tex  (tab:grid: main schedule per dataset by outage length; tab:gainage: gain by age of the
     replaced readings; tab:schedgrid: schedule change summary)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from pfi.runner import RES

G = pd.read_csv(RES / "exp45_grid_summary.csv"); GA = pd.read_csv(RES / "exp45_gain_by_age.csv")
SC = pd.read_csv(RES / "exp45_schedule_change.csv") if (RES / "exp45_schedule_change.csv").exists() else None
NAME = {"ai4i": "AI4I-PMDI", "fd001": "FD001", "fd002": "FD002 (normalized)"}
MAIN = {"ai4i": "realistic", "fd001": "uniform", "fd002": "uniform"}
m = lambda v: f"{v:.3f}".replace("-", "$-$")
sg = lambda v: ("+" if v >= 0 else "$-$") + f"{abs(v):.3f}"
ci = lambda a, lo, hi: f"{sg(a)} ({sg(lo)} to {sg(hi)})"
R = r"\revc"


def table(label, cap, spec, head, body, size=r"\footnotesize"):
    return "\n".join([r"\begin{table}[tbp]", r"\centering", rf"\caption{{{cap}}}\label{{{label}}}", size, r"\setlength{\tabcolsep}{3pt}",
                      r"\begin{adjustbox}{max width=\linewidth,max totalheight=0.8\textheight}", rf"\begin{{tabular}}{{{spec}}}",
                      r"\toprule", head + r" \\", r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""])


out = []
# grid: main schedule, rate 0.3, by L
body = []
for d in ("ai4i", "fd001", "fd002"):
    g = G[(G.dataset == d) & (G.schedule == MAIN[d]) & (G.rate == 0.3)].sort_values("L")
    if not len(g):
        continue
    body.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{NAME[d]}, {MAIN[d]} schedule}}}} \\")
    for _, r in g.iterrows():
        body.append(" & ".join([str(int(r.L)) if r.L else "none", f"{r.age_mean:.1f}", f"{r.E_slow:.2f}", m(r.PR_current), m(r.PR_AMA),
                                ci(r.gain, r.gain_lo, r.gain_hi), ci(r.gate_gain, r.gate_lo, r.gate_hi)]) + r" \\")
spec = f">{{{R}\\centering\\arraybackslash}}p{{0.09\\linewidth-6pt}}" + "".join(
    f">{{{R}\\centering\\arraybackslash}}p{{{w}\\linewidth-6pt}}" for w in (0.10, 0.10, 0.09, 0.09, 0.27, 0.26))
out.append(table("tab:grid", "Systematic grid of consecutive missing observations: outages cover 30\\% of inspections, with the given "
                 "mean length (3 seeds). Age: mean age, in inspections, of the last readings; $E$: evidence retention of the slow "
                 "sensors (AI4I-PMDI: temperatures and tool wear) or median over sensors (C-MAPSS); gains with 95\\% paired bootstrap "
                 "intervals over machines", spec,
                 r"\textbf{Mean outage length} & \textbf{Age} & \textbf{$E$} & \textbf{PR-AUC current} & \textbf{PR-AUC AMA} & "
                 r"\textbf{Gain of AMA over current} & \textbf{Gain of gate over AMA}", body))

# gain by age
body = []
order = list(dict.fromkeys(GA.age))
for d in ("ai4i", "fd001", "fd002"):
    g = GA[GA.dataset == d].set_index("age")
    cells = [NAME[d]]
    for a in order:
        if a in g.index and not pd.isna(g.loc[a].get("gain", np.nan)):
            r = g.loc[a]; star = "" if r.lo > 0 else "$^\\dagger$"
            cells.append(f"{sg(r.gain)}{star}")
        else:
            cells.append("--")
    body.append(" & ".join(cells) + r" \\")
spec = f">{{{R}\\raggedright\\arraybackslash}}p{{0.16\\linewidth-6pt}}" + "".join(f">{{{R}\\centering\\arraybackslash}}p{{{0.84 / len(order):.3f}\\linewidth-6pt}}" for _ in order)
out.append(table("tab:gainage", "PR-AUC gain of AMA over current readings by the mean age (inspections) of the readings that stand in "
                 "for the missing ones, all grid cells pooled (3 seeds). $^\\dagger$: the 95\\% bootstrap interval includes zero; "
                 "--: fewer than 20 faults in the band", spec, r"\textbf{Dataset} & " + " & ".join(rf"\textbf{{{a}}}" for a in order), body))

if SC is not None:
    body = []
    for d, g in SC.groupby("dataset", sort=False):
        same, ch = g[g.same], g[~g.same]
        body.append(" & ".join([NAME[d], str(len(ch)), f"{m(same.PR_current.mean())} / {m(same.PR_AMA.mean())}",
                                f"{m(ch.PR_current.mean())} / {m(ch.PR_AMA.mean())}",
                                f"{sg(ch.gain.min())} to {sg(ch.gain.max())}", f"{int((ch.gain > 0).sum())} of {len(ch)}",
                                f"{sg(ch.gate_gain.min())} to {sg(ch.gate_gain.max())}"]) + r" \\")
    spec = f">{{{R}\\raggedright\\arraybackslash}}p{{0.15\\linewidth-6pt}}" + "".join(
        f">{{{R}\\centering\\arraybackslash}}p{{{w}\\linewidth-6pt}}" for w in (0.09, 0.15, 0.15, 0.16, 0.12, 0.18))
    out.append(table("tab:schedgrid", "Change of inspection schedule between training and test machines (every ordered pair of "
                     "schedules, 3 seeds). PR-AUC as current / AMA", spec,
                     r"\textbf{Dataset} & \textbf{Changed pairs} & \textbf{Same schedule} & \textbf{Changed schedule} & "
                     r"\textbf{Gain of AMA, range} & \textbf{Pairs with a gain} & \textbf{Gain of gate over AMA, range}", body))

(RES / "exp45_tables.tex").write_text("\n".join(out), encoding="utf-8"); print("written")
