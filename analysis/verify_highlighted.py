"""Recompute every value that is highlighted (\\hl) in Chapters 3 and 4 from the current results, with the
definition stated in each table, and print it next to the value in the thesis. 29 Nov 2026.

Run from pfi_experiments_code:  python analysis/verify_highlighted.py
Out: results/verify_highlighted.csv (location, quantity, thesis value, recomputed value)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from pfi.data import load_ai4i
from pfi.schedules import ai4i_realistic

import os
R = Path(os.environ.get("VERIFY_RESULTS", ROOT / "results")); PRED = R / "predictions"; SV = R / "supervisor_nov"
rows = []


def add(where, what, thesis, new):
    rows.append(dict(where=where, what=what, thesis=thesis, new=new))


e1 = pd.read_csv(R / "exp1_ai4i_methods.csv")
g1 = e1.groupby(["scenario", "method"])

# Table 4.1 (tab:scenarios): ROC-AUC, recall, precision at the default threshold, hidden-fault recall
for lab, sc, m, th in [("S0", "S0", "current", ["0.969", "77%", "0.87", "-"]), ("REF", "REF", "complete", ["0.957", "70%", "0.74", "-"]),
                       ("S1", "S1", "current", ["0.861", "38%", "0.59", "20%"]), ("S2", "S2", "current", ["0.776", "29%", "0.71", "4%"])]:
    d = g1.get_group((sc, m))
    add("tab:scenarios " + lab, "PR-AUC (not highlighted)", "", f"{d.PR_AUC.mean():.3f} ± {d.PR_AUC.std():.3f}")
    add("tab:scenarios " + lab, "ROC-AUC", th[0], f"{d.ROC_AUC.mean():.3f}")
    add("tab:scenarios " + lab, "recall", th[1], f"{100 * d.recall.mean():.0f}%")
    add("tab:scenarios " + lab, "precision", th[2], f"{d.precision.mean():.2f}")
    if sc in ("S1", "S2"):
        add("tab:scenarios " + lab, "hidden-fault recall (default threshold)", th[3], f"{100 * d.recall_hidden.mean():.1f}%")

# Table 4.3 (tab:idreps): SD, ROC-AUC, Brier
names = {"current": "Current readings only", "locf": "LOCF imputation", "locf_ind": "LOCF + flags",
         "locf_ind_age": "LOCF + flags + age", "trend_impute": "Trend extrapolation", "cur_lags": "Last three values",
         "cur_window": "Window mean and slope", "cur_ewma": "Exp. weighted mean", "cur_last": "AMA",
         "cur_last_age": "AMA + age", "gated": "Reliability gate"}
for m, n in names.items():
    d = g1.get_group(("S1", m))
    add("tab:idreps " + n, "PR-AUC (not highlighted)", "", f"{d.PR_AUC.mean():.3f}")
    add("tab:idreps " + n, "SD", "", f"{d.PR_AUC.std():.3f}")
    add("tab:idreps " + n, "ROC-AUC", "", f"{d.ROC_AUC.mean():.3f}")
    add("tab:idreps " + n, "Brier", "", f"{d.Brier.mean():.3f}")
add("Sec 4.9.3 text", "AMA on published schedule S0", "0.864", f"{g1.get_group(('S0', 'cur_last')).PR_AUC.mean():.3f}")

# Table 4.4 (tab:paired)
pp = pd.read_csv(R / "stats_study1_pairs.csv")
for r in pp.itertuples():
    add(f"tab:paired {r.compared} vs {r.baseline}", "seeds / diff / interval / Holm p", "",
        f"{r.seeds_improved} of 5 / {r.diff:+.3f} / {r.lo:.3f} to {r.hi:.3f} / {r.p_holm:.3f}")

# Recall at 1 false alarm per 100 (exp15) and by failure type (sv_point3)
x = pd.read_csv(R / "exp15_fixed_false_alarm.csv"); x = x[x.FA_target_per100 == 1].groupby("method").mean(numeric_only=True)
for m in ["current", "cur_last", "locf_ind_age"]:
    add("tab:fixedfa " + m, "recall hidden / visible / all (not highlighted)", "",
        f"{100 * x.loc[m, 'recall_hidden']:.1f} / {100 * x.loc[m, 'recall_visible']:.1f} / {100 * x.loc[m, 'recall_all']:.1f}")
add("tab:bytype Random failures", "current / AMA", "4.2% / 6.3%",
    f"{100 * x.loc['current', 'recall_random']:.1f}% / {100 * x.loc['cur_last', 'recall_random']:.1f}%")
p3 = pd.read_csv(SV / "p3_by_type_and_group.csv")
for m in ["current", "cur_last", "locf_ind"]:
    p3[f"c_{m}"] = p3[f"recall_{m}"] * p3["n"]
full = {"HDF": "Heat dissipation", "PWF": "Power", "OSF": "Overstrain", "TWF": "Tool wear"}
for ft in ["HDF", "PWF", "OSF", "TWF"]:
    for st in ["hidden", "visible"]:
        s = p3[(p3.fault == ft) & (p3.status == st)].groupby("seed")[["n", "c_current", "c_cur_last"]].sum()
        cur = (s.c_current / s.n).mean(); ama = (s.c_cur_last / s.n).mean()
        add(f"tab:bytype {full[ft]} {st}", "current / AMA (mean of seeds)", "", f"{100 * cur:.1f}% / {100 * ama:.1f}%")
    for g in ["A", "B", "C"]:
        s = p3[(p3.fault == ft) & (p3.group_measured == g)]
        if len(s) == 0:
            continue
        n = s.n.sum()
        add(f"tab:bytypegroup {full[ft]} {g} ({s.status.iloc[0]})", "records / current / LOCF+flags / AMA (pooled)", "",
            f"{n} / {s.c_current.sum() / n:.2f} / {s.c_locf_ind.sum() / n:.2f} / {s.c_cur_last.sum() / n:.2f}")

# Worked example: machine 54, seed 0
ds = load_ai4i(); sch = ai4i_realistic(ds, 100)
pc = np.load(PRED / "ai4i_S1_current_s0.npz")["p"]; pa = np.load(PRED / "ai4i_S1_cur_last_s0.npz")["p"]
idx = np.where(ds.unit == 54)[0]; idx = idx[np.argsort(ds.order[idx], kind="stable")]
target = int(pd.Timestamp("2016-11-05 13:25").value // 10**9)   # the failure described in Section 4.7
fail = [i for i in idx if ds.y[i] == 1 and ds.meta["mode"][i] == "HDF" and int(ds.order[i]) == target]
if fail:
    f = fail[-1]; k = list(idx).index(f)
    for i in idx[max(0, k - 11):k + 1]:
        grp = sch[i]; meas = ds.groups[grp]
        vals = {c: ds.X[c].iloc[i] for c in ds.X.columns if c in meas}
        t = pd.Timestamp(int(ds.order[i]), unit="s")
        add("tab:example", f"{t:%d %b %Y %H:%M} group {grp}", "", ", ".join(f"{c}={v:g}" for c, v in vals.items())
            + f" | label={ds.meta['mode'][i] if ds.y[i] else 'Normal'}")
    add("tab:example text", "fault probability current / AMA", "0.20 / 0.94", f"{pc[f]:.2f} / {pa[f]:.2f}")
    add("tab:example text", "true temperatures on failure day", "303.0 / 311.2", f"{ds.X['air'].iloc[f]:.1f} / {ds.X['proc'].iloc[f]:.1f}")
else:
    add("tab:example", "machine 54 HDF failure", "", "NOT FOUND")

# Table 4.13 (tab:complete), Table 4.14 (tab:forward)
c = pd.read_csv(R / "exp11_complete_with_history.csv").groupby(["dataset", "variant"]).PR_AUC.mean()
for dsn in ["AI4I-PMDI", "C-MAPSS FD001", "C-MAPSS FD002"]:
    add("tab:complete " + dsn, "complete / +last / change", "",
        f"{c[(dsn, 'complete')]:.3f} / {c[(dsn, 'complete+last')]:.3f} / {c[(dsn, 'complete+last')] - c[(dsn, 'complete')]:+.3f}")
f9 = pd.read_csv(R / "exp9_forward_in_time.csv").groupby(["cutoff_quantile", "method"]).mean(numeric_only=True)
for q in [0.5, 0.7]:
    for m in ["current", "cur_last"]:
        r = f9.loc[(q, m)]
        add(f"tab:forward {int(q * 100)}% {m}", "PR-AUC / hidden recall / FA per 100", "",
            f"{r.PR_AUC:.3f} / {100 * r.recall_hidden:.0f}% / {r.FA_per100:.1f}")

# Table 4.18 (tab:cmapss): FD001 raw history, FD002 normalised within condition
e5 = pd.read_csv(R / "exp5_operating_conditions.csv").groupby(["fd", "history", "method"]).mean(numeric_only=True)
for fd, hist, comp in [("FD001", "raw", "complete-raw"), ("FD002", "normalised", "complete-normalised")]:
    for m, lab in [("current", "Current"), ("cur_last", "AMA"), ("cur_window", "Window")]:
        r = e5.loc[(fd, hist, m)]
        add(f"tab:cmapss {fd} {lab}", "PR / ROC / recall / precision / FA", "",
            f"{r.PR_AUC:.3f} / {r.ROC_AUC:.3f} / {r.recall:.2f} / {r.precision:.2f} / {r.FA_per100:.1f}")
    r = e5.loc[(fd, comp, "complete")]
    add(f"tab:cmapss {fd} Complete", "PR / ROC / recall / precision / FA", "",
        f"{r.PR_AUC:.3f} / {r.ROC_AUC:.3f} / {r.recall:.2f} / {r.precision:.2f} / {r.FA_per100:.1f}")

# Chapter 3 text: ROC-AUC of current and AMA for the seed shown in the ROC/PR figure (seed 0)
d0 = e1[(e1.scenario == "S1") & (e1.seed == 0)].set_index("method")
add("methodology text (fig:rocpr)", "ROC-AUC current / AMA, seed 0", "0.85 / 0.93",
    f"{d0.loc['current', 'ROC_AUC']:.2f} / {d0.loc['cur_last', 'ROC_AUC']:.2f}")

out = pd.DataFrame(rows); out.to_csv(R / "verify_highlighted.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(out.to_string(index=False))
