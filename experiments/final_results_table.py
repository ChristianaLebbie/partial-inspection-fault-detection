"""Final results table for the router study (Prof. Xu, Dec 2026). Reads only saved results; computes nothing new
except the MetroPT Wilcoxon tests (paired over event x schedule, PR-AUC, 15 pairs).
Out: results/FINAL_results_table.csv and results/FINAL_results_table.md"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from scipy.stats import wilcoxon
from pfi.runner import RES

NAME = {"ai4i": "AI4I-PMDI", "fd001": "C-MAPSS FD001", "fd002": "C-MAPSS FD002", "fd003": "C-MAPSS FD003",
        "fd004": "C-MAPSS FD004", "scania": "SCANIA (2,121-truck sample)"}
ROLE = {"fd003": "confirmatory", "fd004": "confirmatory"}
rows = []

# 1. pre-registered confirmatory run (exp52): SELECT against the primary references and the ablations
for d in ["fd003", "fd004", "fd001", "fd002", "ai4i", "scania"]:
    T = pd.read_csv(RES / f"exp52_{d}_tests.csv")
    for _, r in T.iterrows():
        rows.append(dict(block="A. Pre-registered (exp52)", dataset=NAME[d], role=ROLE.get(d, "development"),
                         kind=r["kind"], method=r["method"], versus=r["versus"], method_PRAUC=r["method_PRAUC"],
                         versus_PRAUC=r["versus_PRAUC"], diff=r["diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                         p=r["p"], p_holm=r["p_holm"], better=r["better"], test="paired bootstrap over machines"))

# 2. evidence-aware stacking (exp53), development only
for d in ["ai4i", "fd001"]:
    T = pd.read_csv(RES / f"exp53_{d}_tests.csv"); L = pd.read_csv(RES / f"exp53_{d}.csv").groupby("method").PR_AUC.mean()
    for _, r in T.iterrows():
        rows.append(dict(block="B. Evidence-aware stacking (exp53)", dataset=NAME[d], role="development", kind="exploratory",
                         method="EAS_CHS", versus=r["versus"], method_PRAUC=round(L["EAS_CHS"], 4), versus_PRAUC=round(L[r["versus"]], 4),
                         diff=r["diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"], p_holm=None, better=r["better"],
                         test="paired bootstrap over machines"))

# 3. SCANIA full fleet (exp50, experts C and H only)
T = pd.read_csv(RES / "exp50_scania_full_vs.csv")
for _, r in T.iterrows():
    rows.append(dict(block="C. SCANIA full fleet (exp50)", dataset="SCANIA (23,550 trucks)", role="additional", kind="additional",
                     method="router_CH", versus=r["versus"], method_PRAUC=r["router_PRAUC"], versus_PRAUC=r["its_PRAUC"],
                     diff=r["diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p=r["p"], p_holm=r["p_holm"], better=r["better"],
                     test="paired bootstrap over trucks"))

G = pd.read_csv(RES / "exp55_scania_full_vs_gru.csv").iloc[0]  # GRU on the full fleet (exp55), stand-alone, not in the Holm family
rows.append(dict(block="C. SCANIA full fleet (exp50)", dataset="SCANIA (23,550 trucks)", role="additional", kind="additional",
                 method="router_CH", versus="GRU (exp55)", method_PRAUC=G["router_PRAUC"], versus_PRAUC=G["GRU_PRAUC"],
                 diff=G["diff"], ci_lo=G["ci95_lo"], ci_hi=G["ci95_hi"], p=G["p"], p_holm=None, better=G["better"],
                 test="paired bootstrap over trucks"))

# 4. validation-selected GRU on the full SCANIA fleet (exp56, Addendum 2)
T = pd.read_csv(RES / "exp56_scania_full_vs_tuned.csv").iloc[0]
S = pd.read_csv(RES / "exp56_scores.csv")
rows.append(dict(block="F. SCANIA full fleet, validation-selected GRU (exp56, Addendum 2)",
                 dataset="SCANIA (23,550 trucks)", role="additional", kind="additional",
                 method="router_CH", versus="validation-selected GRU (exp56)", method_PRAUC=T["router_CH"],
                 versus_PRAUC=T["tuned_GRU"], diff=T["diff"], ci_lo=T["ci95_lo"], ci_hi=T["ci95_hi"],
                 p=T["p"], p_holm=None, better=f"{int((S.router_CH > S.tuned).sum())}/{len(S)}",
                 test="paired bootstrap over trucks; GRU selected by validation PR-AUC per outer fold"))

# 5. MetroPT-3, both inner-fold groupings
# exp51 hour and day_rerun come from the same code (19 Dec 2026) and give identical baselines; the first exp51 day run
# (00:13, results/exp51_metropt.csv) had different baseline scores from an earlier version of the script and is not used.
R5 = ["ev_gate", "AMA", "locf_ind", "current", "GRU_days"]
for f, grp, me, refs in [("exp51_metropt_hour.csv", "hour", "router_CH", R5), ("exp51_metropt_hour.csv", "hour", "router_CHS", R5),
                         ("exp51_metropt_day_rerun.csv", "day", "router_CH", R5), ("exp51_metropt_day_rerun.csv", "day", "router_CHS", R5)]:
    D = pd.read_csv(RES / f); D = D[D.FA_target_per_day == 1.0].pivot_table(index=["event", "seed"], columns="method", values="PR_AUC")
    for v in refs:
        diff = D[me] - D[v]
        rows.append(dict(block="D. MetroPT-3 (exp51, same code for both groupings)", dataset=f"MetroPT-3 (inner folds by {grp})", role="additional",
                         kind="additional", method=me, versus=v, method_PRAUC=round(D[me].mean(), 4), versus_PRAUC=round(D[v].mean(), 4),
                         diff=round(diff.mean(), 4), ci_lo=None, ci_hi=None, p=round(wilcoxon(D[me], D[v]).pvalue, 4), p_holm=None,
                         better=f"{int((diff > 0).sum())}/{len(diff)}", test="Wilcoxon over event x schedule"))

F = pd.DataFrame(rows); F.to_csv(RES / "FINAL_results_table.csv", index=False)

fmt = lambda x, k=4: "" if pd.isna(x) else f"{x:.{k}f}"
md = ["# Final results: router study (generated by experiments/final_results_table.py)", "",
      "PR-AUC of the method against each reference; diff = method minus reference; p two-sided; "
      "Holm within the pre-registered primary family of each dataset. Nothing here is selected or rounded up.", ""]
for blk, G in F.groupby("block", sort=False):
    md += [f"## {blk}", "", "| Dataset | Role | Kind | Method | vs | Method PR-AUC | vs PR-AUC | Diff | 95% CI | p | Holm p | Better |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in G.iterrows():
        ci = "" if pd.isna(r.ci_lo) else f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
        md.append(f"| {r.dataset} | {r.role} | {r.kind} | {r.method} | {r.versus} | {fmt(r.method_PRAUC)} | {fmt(r.versus_PRAUC)} | "
                  f"{r['diff']:+.4f} | {ci} | {fmt(r.p, 3)} | {fmt(r.p_holm, 3)} | {r.better} |")
    md.append("")

# headline: primary tests passed per dataset (Holm < 0.05)
md += ["## Summary: pre-registered primary tests passed (Holm p < 0.05, SELECT better)", "",
       "| Dataset | Role | vs AMA | vs evidence gate | vs LOCF + ind. | vs GRU |", "|---|---|---|---|---|---|"]
P = F[(F.block.str.startswith("A")) & (F.kind == "primary")]
for ds, G in P.groupby("dataset", sort=False):
    cell = lambda r: ("pass" if (r.p_holm < .05 and r["diff"] > 0) else "fail (SELECT worse)" if (r.p_holm < .05) else "n.s.") + f" ({r['diff']:+.4f}, p={r.p_holm:.3f})"
    c = [cell(r) for _, r in G.iterrows()]
    md.append(f"| {ds} | {G.role.iloc[0]} | " + " | ".join(c) + " |")
# equivalence (TOST from the same bootstrap, 90% CI within +/- r x GRU PR-AUC; Addendum 1, margin set after exp52 CIs were seen)
E = pd.read_csv(RES / "exp54_equivalence.csv")
E2 = pd.read_csv(RES / "exp55_scania_full_vs_gru.csv").iloc[0]
yn = lambda b: "equivalent" if bool(b) else "not equivalent"
md += ["", "## E. Equivalence with the GRU (TOST, 90% CI inside +/- margin; margin = r x GRU PR-AUC)", "",
       "Margin fixed in PREREGISTRATION_router.md Addendum 1 after the exp52 95% CIs had been seen; all three margins reported. "
       "'Not equivalent' with a positive interval means the method is better than the GRU by more than the margin.", "",
       "| Dataset | Method | GRU PR-AUC | Diff | 90% CI | r = 0.5% | r = 1% (primary) | r = 2% |", "|---|---|---|---|---|---|---|---|"]
for _, r in E.iterrows():
    md.append(f"| {NAME[r.data]} | SELECT | {r.GRU_PRAUC:.4f} | {r['diff']:+.4f} | [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | "
              f"{yn(r['equivalent_0.5%'])} | {yn(r['equivalent_1.0%'])} | {yn(r['equivalent_2.0%'])} |")
md.append(f"| SCANIA (23,550 trucks) | router_CH | {E2.GRU_PRAUC:.4f} | {E2['diff']:+.4f} | [{E2.ci90_lo:+.4f}, {E2.ci90_hi:+.4f}] | "
          f"{yn(E2['equivalent_0.5%'])} | {yn(E2['equivalent_1.0%'])} | {yn(E2['equivalent_2.0%'])} |")
(RES / "FINAL_results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
