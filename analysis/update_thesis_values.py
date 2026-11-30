"""Write the rerun values (29 Nov 2026) into the thesis LaTeX and remove the \\hl highlighting.

Every table row is regenerated from the results files of the rerun; sentences that quote those values are updated
with exact string replacements (each must match once, otherwise the script stops).
Run from pfi_experiments_code:  python analysis/update_thesis_values.py
"""
import re, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; SV = R / "supervisor_nov"
TEX = ROOT.parent / "overleaf_git" / "chapters"


def pct(v, d=1):
    return f"{100 * v:.{d}f}\\%"


def sgn(v):
    return ("+" if v >= 0 else "$-$") + f"{abs(v):.3f}"


def num(v):
    return ("$-$" if v < 0 else "") + f"{abs(v):.3f}"


e1 = pd.read_csv(R / "exp1_ai4i_methods.csv"); g1 = e1.groupby(["scenario", "method"])
rows = {}  # label prefix -> new row text (without trailing \\)

# Table 4.1 scenarios
for lab, sc, m, hid in [("Published schedule (S0)", "S0", "current", "none hidden"), ("Complete data (REF)", "REF", "complete", "none hidden"),
                        ("Realistic schedule (S1)", "S1", "current", None), ("Trained on S0, used on S1 (S2)", "S2", "current", None)]:
    d = g1.get_group((sc, m))
    h = hid or f"{100 * d.recall_hidden.mean():.0f}\\%"
    rows[lab] = (f"{lab} & {d.PR_AUC.mean():.3f} $\\pm$ {d.PR_AUC.std():.3f} & {d.ROC_AUC.mean():.3f} & "
                 f"{100 * d.recall.mean():.0f}\\% & {d.precision.mean():.2f} & {h}")

# Table 4.3 representations
reps = [("Current readings only", "current"), ("LOCF imputation", "locf"), ("LOCF + missing flags", "locf_ind"),
        ("LOCF + missing flags + age", "locf_ind_age"), ("Trend extrapolation + flags + age", "trend_impute"),
        ("Current + last three values", "cur_lags"), ("Current + window mean and slope", "cur_window"),
        ("Current + exponentially weighted mean", "cur_ewma"), ("Current + last value (AMA)", "cur_last"),
        ("Current + last value + age", "cur_last_age"), ("Reliability-gated last value", "gated")]
idreps = []
for lab, m in reps:
    d = g1.get_group(("S1", m))
    idreps.append(f"{lab} & {d.PR_AUC.mean():.3f} & {d.PR_AUC.std():.3f} & {d.ROC_AUC.mean():.3f} & {d.Brier.mean():.3f}")

# Table 4.4 paired comparisons (Holm-adjusted rows from study1_stats)
pp = pd.read_csv(R / "stats_study1_pairs.csv").set_index(["baseline", "compared"])
for lab, key in [("LOCF vs current readings only", ("current", "locf")), ("LOCF + flags vs current readings only", ("current", "locf_ind")),
                 ("LOCF + flags vs LOCF", ("locf", "locf_ind")), ("AMA + age vs AMA", ("cur_last", "cur_last_age")),
                 ("Last three values vs AMA", ("cur_last", "cur_lags")), ("Window mean and slope vs AMA", ("cur_last", "cur_window")),
                 ("Exponentially weighted mean vs AMA", ("cur_last", "cur_ewma")), ("Reliability gate vs AMA", ("cur_last", "gated"))]:
    r = pp.loc[key]
    lo = 0.0 if abs(r.lo) < 0.0005 else r.lo
    p = "1.00" if r.p_holm >= 0.995 else (f"{r.p_holm:.3f}" if r.p_holm < 0.1 else f"{r.p_holm:.2f}")
    rows[lab] = f"{lab} & {int(r.seeds_improved)} of 5 & {sgn(r['diff'])} & {num(lo)} to {num(r.hi)} & {p}"

# Table 4.8 recall by failure type (mean over seeds of per-seed recall) and Table 4.9 by inspection group (pooled)
p3 = pd.read_csv(SV / "p3_by_type_and_group.csv")
for m in ["current", "cur_last", "locf_ind"]:
    p3[f"c_{m}"] = p3[f"recall_{m}"] * p3["n"]
full = {"HDF": "Heat dissipation", "PWF": "Power", "OSF": "Overstrain", "TWF": "Tool wear"}
bt = {}; bytype = []
for ft, name in full.items():
    vals = []
    for st in ["hidden", "visible"]:
        s = p3[(p3.fault == ft) & (p3.status == st)].groupby("seed")[["n", "c_current", "c_cur_last"]].sum()
        cur, ama = (s.c_current / s.n).mean(), (s.c_cur_last / s.n).mean()
        bt[(ft, st)] = (cur, ama); vals += [pct(cur), pct(ama)]
    bytype.append(f"{name} & " + " & ".join(vals))
x = pd.read_csv(R / "exp15_fixed_false_alarm.csv"); x = x[x.FA_target_per100 == 1].groupby("method").mean(numeric_only=True)
bytype.append(f"Random failures &  &  & {pct(x.loc['current', 'recall_random'])} & {pct(x.loc['cur_last', 'recall_random'])}")
grp = {}
for ft, name in full.items():
    for g in "ABC":
        s = p3[(p3.fault == ft) & (p3.group_measured == g)]
        n = int(s.n.sum()); grp[(ft, g)] = (n, s.c_current.sum() / n, s.c_locf_ind.sum() / n, s.c_cur_last.sum() / n, s.status.iloc[0])
tw = [grp[("TWF", g)] for g in "ABC"]
rng = lambda i: f"{min(t[i] for t in tw):.2f}--{max(t[i] for t in tw):.2f}"

# Worked example probabilities
ds_p = {m: np.load(R / "predictions" / f"ai4i_S1_{m}_s0.npz")["p"] for m in ["current", "cur_last"]}
sys.path.insert(0, str(ROOT / "src"))
from pfi.data import load_ai4i
ds = load_ai4i()
f = int(np.where((ds.unit == 54) & (ds.order == int(pd.Timestamp("2016-11-05 13:25").value // 10**9)))[0][0])
pc, pa = ds_p["current"][f], ds_p["cur_last"][f]

# Tables 4.12 complete data, 4.13 forward in time, 4.17 C-MAPSS
c = pd.read_csv(R / "exp11_complete_with_history.csv").groupby(["dataset", "variant"]).PR_AUC.mean()
for lab, dsn in [("AI4I-PMDI (5 seeds)", "AI4I-PMDI"), ("C-MAPSS FD001 (3 seeds)", "C-MAPSS FD001"), ("C-MAPSS FD002 (3 seeds)", "C-MAPSS FD002")]:
    a, b = c[(dsn, "complete")], c[(dsn, "complete+last")]
    rows[lab] = f"{lab} & {a:.3f} & {b:.3f} & {sgn(b - a)}"
f9 = pd.read_csv(R / "exp9_forward_in_time.csv").groupby(["cutoff_quantile", "method"]).mean(numeric_only=True)
fw = {}
for q, lab in [(0.5, "Earliest 50\\%"), (0.7, "Earliest 70\\%")]:
    for m, rl in [("current", "Current readings only"), ("cur_last", "AMA")]:
        r = f9.loc[(q, m)]; fw[(q, m)] = r
        first = f"{lab} & {rl}" if m == "current" else f" & {rl}"
        rows[(q, m)] = f"{first} & {r.PR_AUC:.3f} & {100 * r.recall_hidden:.0f}\\% & {r.FA_per100:.1f}"
e5 = pd.read_csv(R / "exp5_operating_conditions.csv").groupby(["fd", "history", "method"]).mean(numeric_only=True)
cm = {}
for fd, hist, comp in [("FD001", "raw", "complete-raw"), ("FD002", "normalised", "complete-normalised")]:
    for m, rl in [("current", "Current readings only"), ("cur_last", "AMA"), ("cur_window", "Window of recent readings"), ("complete", "Complete data")]:
        r = e5.loc[(fd, comp, "complete")] if m == "complete" else e5.loc[(fd, hist, m)]; cm[(fd, m)] = r
        first = f"{fd} & {rl}" if m == "current" else f" & {rl}"
        rows[(fd, m)] = f"{first} & {r.PR_AUC:.3f} & {r.ROC_AUC:.3f} & {r.recall:.2f} & {r.precision:.2f} & {r.FA_per100:.1f}"

# ---------------------------------------------------------------- apply to Chapter 4
p = TEX / "experiment_identification.tex"; s = p.read_text(encoding="utf8"); L = s.split("\n")
plain = lambda t: re.sub(r"\\hl\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", t)
done = set()


def set_row(match, new):
    hits = [i for i, l in enumerate(L) if match(plain(l))]
    assert len(hits) == 1, (new[:40], hits)
    L[hits[0]] = new + r" \\"; done.add(new[:30])


for k, new in rows.items():
    if isinstance(k, str):
        set_row(lambda t, k=k: t.strip().startswith(k) and t.rstrip().endswith("\\\\"), new)
cap = {i for i, l in enumerate(L) if "caption{" in l}


def in_table(label):
    start = next(i for i, l in enumerate(L) if f"label{{{label}}}" in l)
    end = next(i for i in range(start, len(L)) if "end{table}" in L[i])
    return start, end


# forward and C-MAPSS rows: identify by position inside their tables
for label, keys in [("tab:forward", [(0.5, "current"), (0.5, "cur_last"), (0.7, "current"), (0.7, "cur_last")]),
                    ("tab:cmapss", [(fd, m) for fd in ("FD001", "FD002") for m in ("current", "cur_last", "cur_window", "complete")])]:
    a, b = in_table(label)
    body = [i for i in range(a, b) if L[i].rstrip().endswith("\\\\") and "textbf" not in L[i]]
    assert len(body) == len(keys), (label, len(body))
    for i, k in zip(body, keys):
        L[i] = rows[k] + r" \\"
for label, new in [("tab:idreps", idreps), ("tab:bytype", bytype)]:
    a, b = in_table(label)
    body = [i for i in range(a, b) if L[i].rstrip().endswith("\\\\") and "textbf" not in L[i]]
    assert len(body) == len(new), (label, len(body), len(new))
    for i, t in zip(body, new):
        assert plain(L[i]).split("&")[0].strip() == t.split("&")[0].strip(), (label, L[i][:40], t[:40])
        L[i] = t + r" \\"
# inspection-group table rows
a, b = in_table("tab:bytypegroup")
body = [i for i in range(a, b) if L[i].rstrip().endswith("\\\\") and "textbf" not in L[i]]
order = [("HDF", g) for g in "ABC"] + [("PWF", g) for g in "ABC"] + [("OSF", g) for g in "ABC"]
assert len(body) == 10, len(body)
for i, (ft, g) in zip(body[:9], order):
    n, cu, lo_, am, st = grp[(ft, g)]
    first = full[ft] if g == "A" else ""
    L[i] = f"{first} & {g} ({st}) & {n} & {cu:.2f} & {lo_:.2f} & {am:.2f} \\\\"
L[body[9]] = f"Tool wear & A, B, C & {sum(t[0] for t in tw)} & {rng(1)} & {rng(2)} & {rng(3)} \\\\"
s = "\n".join(L)

# worked example probabilities and sentences quoting changed values
hd, ob, pw = bt[("HDF", "hidden")], bt[("OSF", "hidden")], bt[("PWF", "hidden")]
B, C, OB, PA, HA = grp[("HDF", "B")], grp[("HDF", "C")], grp[("OSF", "B")], grp[("PWF", "A")], grp[("HDF", "A")]
lo_hi = lambda t: (min(t[2], t[3]), max(t[2], t[3]))
rep = [
    (r"the model gives a fault probability of \hl{0.20}", f"the model gives a fault probability of {pc:.2f}"),
    (r"the fault probability rises to \hl{0.94}", f"the fault probability rises to {pa:.2f}"),
    (r"(6.7\%) to about half (48.1\%)", f"({pct(hd[0])}) to about half ({pct(hd[1])})"),
    (r"rise from 16.2\% to 57.9\%", f"rise from {pct(ob[0])} to {pct(ob[1])}"),
    (r"do not improve (51.6\% to 46.3\%)", f"do not improve ({pct(pw[0])} to {pct(pw[1])})"),
    ("With current readings only, 9\\% are caught; with history, 71\\% to 78\\%, almost as many as when the fault is visible.",
     f"With current readings only, {100 * B[1]:.0f}\\% are caught; with history, {100 * lo_hi(B)[0]:.0f}\\% to {100 * lo_hi(B)[1]:.0f}\\%, "
     f"not far below the {100 * min(HA[1:4]):.0f}\\% to {100 * max(HA[1:4]):.0f}\\% caught when the fault is visible."),
    ("history helps much less (31\\% to 34\\%)", f"history helps much less ({100 * lo_hi(C)[0]:.0f}\\% to {100 * lo_hi(C)[1]:.0f}\\%)"),
    ("rise from 27\\% to 82\\% for the same reason", f"rise from {100 * OB[1]:.0f}\\% to {100 * lo_hi(OB)[0]:.0f}--{100 * lo_hi(OB)[1]:.0f}\\% for the same reason"),
    ("stay at about 30\\% whatever is done", f"stay between {100 * min(PA[1:4]):.0f}\\% and {100 * max(PA[1:4]):.0f}\\% whatever is done"),
    ("It also lowers false alarms (3.2 to 2.6 per 100 healthy cycles).",
     f"It also lowers false alarms ({cm[('FD001', 'current')].FA_per100:.1f} to {cm[('FD001', 'cur_last')].FA_per100:.1f} per 100 healthy cycles)."),
    ("Native handling (current readings only) & 0.452 $\\pm$ 0.022", f"Native handling (current readings only) & 0.452 $\\pm$ {g1.get_group(('S1', 'current')).PR_AUC.std():.3f}"),
]
for old, new in rep:
    assert s.count(old) == 1, ("not found once", old[:60], s.count(old))
    s = s.replace(old, new)
s = plain(s)
assert "\\hl{" not in s
p.write_text(s, encoding="utf8")

# Chapter 3: colour note and highlighted ROC values
p = TEX / "methodology.tex"; m = p.read_text(encoding="utf8")
old = ("Where such p-values appear in Chapter 4 (marked in colour), they come from an earlier run in which they were "
       "adjusted for multiple comparisons with the Holm method; the final claims rest on the intervals.")
assert m.count(old) == 1, "colour note not found"
m = m.replace(old, "Where such p-values appear in Chapter 4 (Table~\\ref{tab:paired}), they are adjusted for multiple comparisons "
                   "with the Holm method; the conclusions rest on the intervals.")
m = plain(m); assert "\\hl{" not in m
p.write_text(m, encoding="utf8")

# Other chapters and abstracts: hidden overstrain figures quoted as 16% to 58%
for f in [TEX / "introduction.tex", TEX / "conclusion.tex", TEX / "experiment_reliability.tex", TEX / "literature_review.tex"]:
    t = f.read_text(encoding="utf8"); n0 = t.count("16\\% to 58\\%")
    t = t.replace("16\\% to 58\\%", f"{100 * ob[0]:.0f}\\% to {100 * ob[1]:.0f}\\%")
    if n0: f.write_text(t, encoding="utf8"); print(f.name, "overstrain figure updated", n0)
print("rows written:", len(rows), "| example p:", round(pc, 2), round(pa, 2), "| hidden HDF", pct(hd[0]), pct(hd[1]),
      "| hidden OSF", pct(ob[0]), pct(ob[1]))
