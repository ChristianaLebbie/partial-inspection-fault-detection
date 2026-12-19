"""Pre-registered analysis of exp52 (PREREGISTRATION_router.md). SELECT against AMA, evidence gate, LOCF + indicators
(strongest exp44 family where exp44 exists, otherwise XGBoost) and the GRU expert; ablations against STACK and AVG.
Paired bootstrap over machines (B=1000), pooled over seeds, two-sided; Holm over the primary comparisons per dataset.
Run: DATA=fd003 python experiments/exp52_summary.py   Out: results/exp52_<data>_tests.csv"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from pfi.data import load_ai4i, load_cmapss
from pfi.data_scania import load_scania
from pfi.evaluate import holm
from pfi.runner import PRED, RES
DATA = os.environ.get("DATA", "fd003"); B = int(os.environ.get("B", 1000))
ds = load_ai4i() if DATA == "ai4i" else load_scania(100_000, 24) if DATA == "scania" else load_cmapss(DATA.upper())
y, unit = ds.y, ds.unit; seeds = range(10) if DATA == "ai4i" else range(3)
L = lambda f: (lambda s: np.load(PRED / f"{f}_s{s}.npz")["p"])


def strongest(inp):
    fams = ["xgb", "lgbm", "hgb", "rf", "mlp", "logreg"]
    ok = [f for f in fams if all((PRED / f"exp44_{DATA}_{inp}_{f}_s{s}.npz").exists() for s in seeds)]
    best = max(ok, key=lambda f: np.mean([ap(y, L(f"exp44_{DATA}_{inp}_{f}")(s)) for s in seeds]))
    return f"{inp} ({best})", L(f"exp44_{DATA}_{inp}_{best}")


if DATA in ("ai4i", "fd001", "fd002"):
    prim = dict([strongest("AMA"), strongest("ev_gate"), strongest("locf_ind")])
elif DATA == "scania":
    prim = {"AMA (xgb)": L("exp21_scania_cur_last"), "ev_gate (xgb)": L("exp52_scania_expert_H"), "locf_ind (xgb)": L("exp21_scania_locf_ind")}
else:
    prim = {"AMA (xgb)": L(f"exp52b_{DATA}_AMA"), "ev_gate (xgb)": L(f"exp52_{DATA}_expert_H"), "locf_ind (xgb)": L(f"exp52b_{DATA}_locf_ind")}
prim["GRU expert"] = L(f"exp52_{DATA}_expert_S")
abl = {"STACK (no inspection terms)": L(f"exp52_{DATA}_STACK_CHS"), "AVG": L(f"exp52_{DATA}_AVG_CHS"),
       "expert C (current)": L(f"exp52_{DATA}_expert_C")}
U = np.unique(unit); iu = {u: np.where(unit == u)[0] for u in U}; rng = np.random.default_rng(0)
S = [np.concatenate([iu[u] for u in rng.choice(U, len(U))]) for _ in range(B)]


def test(mname, load_m, ref, load_r, kind):
    D, obs, lev, levm = [], [], [], []
    for s in seeds:
        a, b = load_r(s), load_m(s); lev.append(ap(y, a)); levm.append(ap(y, b)); obs.append(levm[-1] - lev[-1])
        D.append([ap(y[i], b[i]) - ap(y[i], a[i]) for i in S])
    D = np.mean(D, 0); p = max(2 * min((D <= 0).mean(), (D >= 0).mean()), 1 / B)
    return dict(data=DATA, kind=kind, method=mname, versus=ref, method_PRAUC=round(np.mean(levm), 4), versus_PRAUC=round(np.mean(lev), 4),
                diff=round(np.mean(obs), 4), ci_lo=round(np.quantile(D, .025), 4), ci_hi=round(np.quantile(D, .975), 4), p=p,
                better=f"{sum(o > 0 for o in obs)}/{len(obs)}")


rows = [test("SELECT", L(f"exp52_{DATA}_SELECT"), r, f, "primary") for r, f in prim.items()]
for r, h in zip(rows, holm([r["p"] for r in rows])):
    r["p_holm"] = h
for m in ["SELECT", "IA_CHS"]:
    rows += [test(m, L(f"exp52_{DATA}_{m}"), r, f, "ablation") for r, f in abl.items()]
out = pd.DataFrame(rows); out.to_csv(RES / f"exp52_{DATA}_tests.csv", index=False)
pd.set_option("display.width", 250); print(out.drop(columns="data").to_string(index=False))
c = pd.read_csv(RES / f"exp52_{DATA}.csv"); print(c[c.method == "SELECT"][["seed", "chosen"]].to_string(index=False))
