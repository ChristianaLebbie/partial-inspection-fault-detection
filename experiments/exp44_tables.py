"""LaTeX tables of exp44 (strong baselines) for the thesis, from results/exp44_<data>_summary.csv and _vs_AMA.csv.

Run after exp44_summary.py for every dataset:  python experiments/exp44_tables.py
Out:  results/exp44_tables.tex  (tab:strongai4i, tab:strongdiff, tab:strongfam, tab:strongcmapss)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from pfi.runner import RES

NAME = {"current": "Current readings, native missing-value handling",
        "mean_ind": "Mean imputation + indicators", "median_ind": "Median imputation + indicators",
        "knn_ind": "$k$-NN imputation + indicators", "locf": "LOCF", "locf_ind": "LOCF + indicators",
        "locf_ind_time": "LOCF + indicators + temporal features",
        "window": "History window (last three readings + ages)",
        "gru_plus": "GRU (carried values, mask, time gaps)", "grud": "GRU-D",
        "AMA": "AMA", "ev_gate": "Static evidence gate", "complete": "Complete data (not available in practice)"}
GROUPS = [("Current readings only", ["current"]),
          ("Imputation + indicators (no history)", ["mean_ind", "median_ind", "knn_ind"]),
          ("Carry-forward and richer history", ["locf", "locf_ind", "locf_ind_time", "window"]),
          ("Sequence models (tuned)", ["gru_plus", "grud"]),
          ("AMA and gate", ["AMA", "ev_gate"]),
          ("Reference", ["complete"])]
FAMS = [("xgb", "XGB"), ("lgbm", "LGBM"), ("rf", "RF"), ("hgb", "HGB"), ("logreg", "LR"), ("mlp", "MLP")]
FN = {"xgb": "XGBoost", "lgbm": "LightGBM", "rf": "random forest", "hgb": "HGB", "logreg": "logistic regression", "mlp": "MLP"}


def num(v, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    s = f"{v:.{d}f}"
    return s.replace("-", "$-$")


def ci(r, k, d=3, pct=False):
    f = 100 if pct else 1; dd = 1 if pct else d
    v = r.get(k, np.nan)
    if pd.isna(v):
        return "--"
    lo, hi = r.get(f"{k}_lo", np.nan), r.get(f"{k}_hi", np.nan)
    s = num(f * v, dd)
    if not pd.isna(lo):
        s += f" ({num(f * lo, dd)}--{num(f * hi, dd)})"
    return s


def sgn(v, d=3):
    return ("+" if v >= 0 else "$-$") + f"{abs(v):.{d}f}"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def colspec(widths, first=0.30):
    c = f">{{\\revc\\raggedright\\arraybackslash}}p{{{first}\\linewidth-6pt}}"
    return c + "".join(f">{{\\revc\\centering\\arraybackslash}}p{{{w}\\linewidth-6pt}}" for w in widths)


def table(label, caption, spec, head, body):
    return "\n".join([r"\begin{table}[tbp]", r"\centering", rf"\caption{{{caption}}}\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                      r"\begin{adjustbox}{max width=\linewidth,max totalheight=0.8\textheight}",
                      rf"\begin{{tabular}}{{{spec}}}", r"\toprule", head + r" \\", r"\midrule"] + body +
                     [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""])


out = []
S = {d: pd.read_csv(RES / f"exp44_{d}_summary.csv") for d in ("ai4i", "fd001", "fd002") if (RES / f"exp44_{d}_summary.csv").exists()}
V = {d: pd.read_csv(RES / f"exp44_{d}_vs_AMA.csv") for d in S if (RES / f"exp44_{d}_vs_AMA.csv").exists()}

# ---- AI4I main table: tuned best family per fold
if "ai4i" in S:
    A = S["ai4i"]; b = A[A.family == "best"].set_index("input")
    body = []
    for g, inps in GROUPS:
        inps = [i for i in inps if i in b.index]
        if not inps:
            continue
        body.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{g}}}}} \\")
        for i in inps:
            r = b.loc[i].to_dict()
            body.append(" & ".join([NAME[i], ci(r, "PR_AUC"), num(r["PR_AUC_hidden"]), ci(r, "recall_hidden", pct=True),
                                    num(100 * r["recall_fully"], 1), ci(r, "recall_visible", pct=True), num(r["FA_per100"], 2)]) + r" \\")
    out.append(table("tab:strongai4i",
                     "Strong baselines on AI4I-PMDI: for every input, six classifier families (XGBoost, LightGBM, random forest, "
                     "histogram gradient boosting, logistic regression, MLP) are tuned inside each training fold and the family with "
                     "the best inner cross-validated PR-AUC is used; the sequence models are tuned on validation machines (realistic schedule, 10 seeds; 95\\% bootstrap intervals over "
                     "machines in brackets; recall at the threshold set for one false alarm per 100 normal records)",
                     colspec([0.16, 0.10, 0.15, 0.10, 0.15, 0.09], 0.25),
                     r"\textbf{Input} & \textbf{PR-AUC} & \textbf{PR-AUC (hidden faults)} & \textbf{Recall, hidden (\%)} & "
                     r"\textbf{Recall, fully hidden (\%)} & \textbf{Recall, visible (\%)} & \textbf{False alarms per 100}", body))

    # per-family PR-AUC (all tuned)
    body = []
    for g, inps in GROUPS:
        for i in [i for i in inps if i in set(A.input) and i not in ("gru_plus", "grud")]:
            cells = [NAME[i]]
            for f, _ in FAMS:
                r = A[(A.input == i) & (A.family == f)]
                cells.append(num(r.PR_AUC.iloc[0]) if len(r) else "--")
            body.append(" & ".join(cells) + r" \\")
    out.append(table("tab:strongfam", "PR-AUC on AI4I-PMDI of every input with every tuned classifier family (mean over 10 seeds)",
                     colspec([0.11] * 6, 0.32), r"\textbf{Input} & " + " & ".join(rf"\textbf{{{s}}}" for _, s in FAMS), body))

    if "ai4i" in V:
        D = V["ai4i"]; D = D[D.family == "best"]; body = []
        for g, inps in GROUPS:
            for i in [i for i in inps if i != "AMA" and i in set(D.input)]:
                cells = [NAME[i]]
                for m, pct in (("PR_AUC", False), ("PR_AUC_hidden", False), ("recall_hidden", True), ("recall_visible", True)):
                    r = D[(D.input == i) & (D.measure == m)]
                    if not len(r):
                        cells.append("--"); continue
                    r = r.iloc[0]; f = 100 if pct else 1; dd = 1 if pct else 3
                    cells.append(f"{sgn(f * r['diff'], dd)} ({sgn(f * r.lo, dd)} to {sgn(f * r.hi, dd)}), $p_H$ = {pfmt(r.p_holm)}")
                body.append(" & ".join(cells) + r" \\")
        out.append(table("tab:strongdiff",
                         "Each strong baseline minus AMA on AI4I-PMDI, both with the tuned best classifier family: difference "
                         "(95\\% paired bootstrap interval over machines), Holm-adjusted $p$-value $p_H$. Recall in percentage points",
                         colspec([0.18, 0.18, 0.18, 0.18], 0.26),
                         r"\textbf{Input} & \textbf{PR-AUC} & \textbf{PR-AUC, hidden faults} & \textbf{Recall, hidden faults} & \textbf{Recall, visible faults}",
                         body))

# ---- C-MAPSS table
cm = [d for d in ("fd001", "fd002") if d in S]
if cm:
    body = []
    for g, inps in GROUPS:
        inps = [i for i in inps if any(i in set(S[d].input) for d in cm)]
        if not inps:
            continue
        body.append(rf"\multicolumn{{{1 + 2 * len(cm)}}}{{l}}{{\textit{{{g}}}}} \\")
        for i in inps:
            cells = [NAME[i]]
            for d in cm:
                r = S[d][(S[d].input == i) & (S[d].family == "best")]
                if len(r):
                    r = r.iloc[0].to_dict(); cells += [ci(r, "PR_AUC"), num(100 * r["recall_all"], 1)]
                else:
                    cells += ["--", "--"]
            body.append(" & ".join(cells) + r" \\")
    head = r"\textbf{Input} & " + " & ".join(rf"\textbf{{{d.upper()} PR-AUC}} & \textbf{{{d.upper()} recall (\%)}}" for d in cm)
    out.append(table("tab:strongcmapss",
                     "Strong baselines on C-MAPSS (uniform schedule, 3 seeds; FD002 normalized within operating condition with "
                     "training statistics; tuned best classifier family per fold; recall of faulty records at one false alarm per 100)",
                     colspec([0.17, 0.10] * len(cm), 0.30), head, body))

(RES / "exp44_tables.tex").write_text("\n".join(out), encoding="utf-8")
print("written", RES / "exp44_tables.tex")
