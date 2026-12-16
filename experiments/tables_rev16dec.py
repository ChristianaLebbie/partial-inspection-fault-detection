"""Writes the LaTeX bodies of the new tables (revision of 16 Dec 2026) from the result files, so no number is typed
by hand. Out: results/tex/tab_unified.tex, tab_unified_diff.tex, tab_gateablation.tex
"""
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"; OUT = RES / "tex"; OUT.mkdir(exist_ok=True)
f3 = lambda x: "--" if pd.isna(x) else f"{x:.3f}"
pc = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}"
sg = lambda x: ("+" if x >= 0 else "$-$") + f"{abs(x):.3f}"
pv = lambda p: "$<$0.001" if p < 0.001 else f"{min(p, 1.0):.3f}"

# ---- Table: unified baselines
if (RES / "exp41_summary.csv").exists():
    S = pd.read_csv(RES / "exp41_summary.csv").set_index("input")
    ORDER = [("Current readings only", ["xgb_native", "lgbm_native"]),
             ("Imputation + indicators (no history)", ["mean_ind", "median_ind", "knn_ind"]),
             ("Carry-forward of history", ["locf", "locf_ind", "locf_ind_time"]),
             ("Sequence models", ["simple_gru", "grud"]),
             ("AMA and gates", ["AMA", "AMA_lgbm", "r2_gate", "ev_gate"]),
             ("Reference", ["complete"])]
    NAMES = {"xgb_native": "XGBoost, native missing handling", "lgbm_native": "LightGBM, native missing handling",
             "mean_ind": "Mean imputation + indicators", "median_ind": "Median imputation + indicators",
             "knn_ind": "$k$-NN imputation ($k$ = 5) + indicators", "locf": "LOCF", "locf_ind": "LOCF + indicators",
             "locf_ind_time": "LOCF + indicators + temporal features", "simple_gru": "Simple GRU", "grud": "GRU-D",
             "AMA": "AMA (XGBoost)", "AMA_lgbm": "AMA (LightGBM)", "r2_gate": "AMA + age, R\\textsuperscript{2} gate",
             "ev_gate": "Static evidence gate", "complete": "Complete data (not available in practice)"}
    lines = []
    for grp, ms in ORDER:
        ms = [m for m in ms if m in S.index]
        if not ms:
            continue
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{grp}}}}} \\\\")
        for m in ms:
            r = S.loc[m]
            lines.append(f"{NAMES[m]} & {f3(r.PR_AUC)} ({f3(r.PR_AUC_lo)}--{f3(r.PR_AUC_hi)}) & {f3(r.PR_AUC_hidden)} & "
                         f"{pc(r.recall_hidden)} ({pc(r.recall_hidden_lo)}--{pc(r.recall_hidden_hi)}) & {pc(r.recall_fully)} & "
                         f"{pc(r.recall_visible)} ({pc(r.recall_visible_lo)}--{pc(r.recall_visible_hi)}) \\\\")
    (OUT / "tab_unified.tex").write_text("\n".join(lines), encoding="utf-8")

    D = pd.read_csv(RES / "exp41_vs_AMA.csv")
    lines = []
    for grp, ms in ORDER:
        for m in ms:
            if m == "AMA" or m not in set(D.input):
                continue
            d = D[D.input == m].set_index("measure")
            def cell(k, scale=1, nd=3, d=d):
                f = lambda x: ("+" if x >= 0 else "$-$") + f"{abs(x * scale):.{nd}f}"
                return f"{f(d.loc[k, 'diff'])} ({f(d.loc[k, 'lo'])} to {f(d.loc[k, 'hi'])}), $p_H$ = {pv(d.loc[k, 'p_holm'])}"
            lines.append(f"{NAMES[m]} & {cell('PR_AUC')} & {cell('recall_hidden', 100, 1)} & {cell('recall_visible', 100, 1)} \\\\")
    (OUT / "tab_unified_diff.tex").write_text("\n".join(lines), encoding="utf-8")


# ---- Table: gate ablation
G = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("exp43_gate_ablation*.csv")) if "bootstrap" not in f.name])
Bt = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("exp43_gate_ablation_bootstrap*.csv"))])
lines = []
for ds_, g in G.groupby("dataset", sort=False):
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{ds_} ({g.seed.nunique()} seeds)}}}} \\\\")
    for gate in ["no gate (AMA)", "R2 gate", "evidence gate", "Oracle gate"]:
        h = g[g.gate == gate]
        if h.empty:
            continue
        b = Bt[(Bt.dataset == ds_) & (Bt.comparison == f"{gate} - no gate (AMA)")]
        diff = "--" if b.empty else f"{sg(b['diff'].iloc[0])} ({sg(b.lo.iloc[0])} to {sg(b.hi.iloc[0])}), $p$ = {pv(b.p.iloc[0])}"
        hid = f3(h.PR_AUC_hidden.mean()) if "PR_AUC_hidden" in h and h.PR_AUC_hidden.notna().any() else "--"
        name = {"no gate (AMA)": "No gate (AMA)", "R2 gate": "Reconstruction (R\\textsuperscript{2}) gate",
                "evidence gate": "Static evidence gate", "Oracle gate": "Oracle gate (test labels; upper reference)"}[gate]
        lines.append(f"{name} & {f3(h.PR_AUC.mean())} $\\pm$ {f3(h.PR_AUC.std())} & {hid} & {pc(h.recall_at_FA1.mean())} & {diff} \\\\")
(OUT / "tab_gateablation.tex").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
