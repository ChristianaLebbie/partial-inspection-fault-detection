"""Precompute the data for the MetroPT-3 replay demo (demo/app.py).

Uses exactly the thesis protocol (exp16 for current readings and AMA, exp32 for the combined rule):
for each air leak F2, F3, F4 the models are trained only on data recorded before the test period, the alarm
threshold is set on the most recent 20% of the normal training windows for one false alarm per day, and the
combined rule uses the budget share chosen on the previous leak (results/exp32_split_selected.csv).
Nothing in the test period is used for training or for setting thresholds.

Out: demo/demo_runs.parquet, demo/demo_calib.parquet (calibration scores) and demo/demo_meta.json
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
import json
import xgboost as xgb
import numpy as np
import pandas as pd
from pfi.data import load_metropt
from pfi.schedules import random_mix, apply_schedule
from pfi.history import past_features
from pfi.methods import build_features
from pfi.evaluate import fit_predict
from pfi.strong import evidence_table

src = (ROOT / "experiments" / "exp32_split_selected.py").read_text(encoding="utf-8")
ns = {"__file__": str(ROOT / "experiments" / "exp32_split_selected.py")}
exec(src[:src.index("ds = load_metropt()")], ns)        # only the helper functions (augment, fitp, thresholds)
augment, fitp, thresholds = ns["augment"], ns["fitp"], ns["thresholds"]

WIN = pd.Timedelta("10min"); SEEDS = range(5); MODELS = Path(__file__).with_name("models")
SHOW = ["TP2_mean", "Reservoirs_mean", "Oil_temperature_mean", "Motor_current_mean", "COMP_mean"]
ds = load_metropt(); start = ds.meta["start"]; Fl = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in ds.meta["failures"]]
mids = [Fl[k][1] + (Fl[k + 1][0] - Fl[k][1]) / 2 for k in range(3)]
blocks = {"F2": (mids[0], mids[1], Fl[1]), "F3": (mids[1], mids[2], Fl[2]), "F4": (mids[2], start.max() + pd.Timedelta("1h"), Fl[3])}
chosen = pd.read_csv(ROOT / "results" / "exp32_split_selected.csv").drop_duplicates(["event", "seed"], keep="last")
chosen = {(r.event, r.seed): r.chosen_share for r in chosen.itertuples()}
gname = {"A": "Pressures", "B": "Motor current and oil temperature", "C": "Valves and switches"}

out = {"meta": dict(groups={gname[g]: c for g, c in ds.groups.items()}, failures=[(str(a), str(b)) for a, b in Fl]), "runs": {}}
for seed in SEEDS:
    X = apply_schedule(ds.X, random_mix(ds, 100 + seed), ds.groups)
    H = past_features(X, ds.unit, ds.order, stats=("last", "stale"))
    for ev, (a, b, (la, lb)) in blocks.items():
        tr = np.where(start < a)[0]; te = np.where((start >= a) & (start < b))[0]
        trn = tr[ds.y[tr] == 0]; cut = start.iloc[trn].quantile(0.8)
        cal = trn[(start.iloc[trn] >= cut).to_numpy()]; fit = np.setdiff1d(tr, cal); idx = np.concatenate([cal, te])
        cal_days = (start.iloc[cal].max() - start.iloc[cal].min() + WIN).total_seconds() / 86400
        Fc = build_features("current", X, H, ds.static, fit); Fa = build_features("cur_last", X, H, ds.static, fit)
        pc, mc = fit_predict(Fc.iloc[fit], ds.y[fit], Fc.iloc[idx], seed)
        pa, ma = fit_predict(Fa.iloc[fit], ds.y[fit], Fa.iloc[idx], seed)
        Ftr, ytr, sw = augment(Fa, ds.y, ds.unit, fit, seed)
        mh = xgb.XGBClassifier(**ns["PARAMS"], random_state=seed); mh.fit(Ftr, ytr, sample_weight=sw)   # = fitp
        ph = mh.predict_proba(Fa.iloc[idx])[:, 1]
        MODELS.mkdir(exist_ok=True)
        for kind, mdl in (("current", mc), ("ama", ma), ("history", mh)):     # the trained models, for the app
            mdl.get_booster().save_model(str(MODELS / f"{ev}_{seed}_{kind}.ubj"))
        train_info = dict(fit_from=str(start.iloc[fit].min()), fit_to=str(start.iloc[fit].max()), n_fit=int(len(fit)),
                          n_fit_leak=int(ds.y[fit].sum()), cal_from=str(start.iloc[cal].min()), cal_to=str(start.iloc[cal].max()),
                          n_cal=int(len(cal)), features_current=list(Fc.columns), features_ama=list(Fa.columns))
        n = len(cal); rate = min(1.0, 1.0 * cal_days / n)
        thr_c = np.quantile(pc[:n], 1 - rate, method="higher"); thr_a = np.quantile(pa[:n], 1 - rate, method="higher")
        share = chosen.get((ev, seed), 0.9)
        tc, th = thresholds(pc[:n], ph[:n], int(round(cal_days)), share)
        st = start.iloc[te].reset_index(drop=True); yt = ds.y[te]
        meas = pd.DataFrame({gname[g]: X.iloc[te][c].notna().any(axis=1).to_numpy() for g, c in ds.groups.items()})
        df = pd.DataFrame(dict(time=st, label=yt, leak=((st + WIN > la) & (st <= lb)).to_numpy() & (yt == 1),
                               score_current=pc[n:], score_ama=pa[n:], score_history=ph[n:]))
        df["alarm_current"] = df.score_current > thr_c
        df["alarm_ama"] = df.score_ama > thr_a
        df["alarm_combined"] = (df.score_current > tc) | (df.score_history > th)
        df["measured"] = meas.apply(lambda r: ", ".join(k for k, v in r.items() if v) or "none", axis=1)
        for c in ds.X.columns:
            df[f"true_{c}"] = ds.X.iloc[te][c].to_numpy(np.float32)
        for c in ds.X.columns:   # what the system knows at each inspection: reading now, last earlier reading, its age
            df[f"seen_{c}"] = X.iloc[te][c].to_numpy(np.float32)
            df[f"last_{c}"] = H.iloc[te][f"last_{c}"].to_numpy(np.float32)
            df[f"stale_{c}"] = H.iloc[te][f"stale_{c}"].to_numpy(np.float32)
        evid = evidence_table(X, H, ds.y, fit)    # evidence kept by each sensor's last reading (training data only)
        cal_df = pd.DataFrame(dict(score_current=pc[:n], score_ama=pa[:n], score_history=ph[:n]))
        out["runs"][(ev, seed)] = dict(data=df, leak=(str(la), str(lb)), thr=dict(current=thr_c, ama=thr_a, combined=(tc, th)),
                                       share=share, test_days=(st.max() - st.min() + WIN).total_seconds() / 86400,
                                       cal=cal_df, cal_days=cal_days, train=train_info,
                                       evidence={c: dict(S_current=float(evid.loc[c, "S_current"]), S_last=float(evid.loc[c, "S_last"]),
                                                         E=float(evid.loc[c, "E"])) for c in evid.index})
        print(ev, seed, "done", flush=True)
# Portable files for the app: one Parquet table with every run, and a small JSON with leaks and thresholds
here = Path(__file__).parent
frames, cals, meta = [], [], {"meta": out["meta"], "runs": {}}
for (ev, seed), r in out["runs"].items():
    frames.append(r["data"].assign(event=ev, seed=seed)); cals.append(r["cal"].assign(event=ev, seed=seed))
    tc, th = r["thr"]["combined"]
    meta["runs"][f"{ev}_{seed}"] = dict(leak=r["leak"], share=float(r["share"]), test_days=float(r["test_days"]),
                                        thr=dict(current=float(r["thr"]["current"]), ama=float(r["thr"]["ama"]),
                                                 combined=[float(tc), float(th)]),
                                        cal_days=float(r["cal_days"]), evidence=r["evidence"], train=r["train"])
pd.concat(frames, ignore_index=True).to_parquet(here / "demo_runs.parquet", index=False)
pd.concat(cals, ignore_index=True).to_parquet(here / "demo_calib.parquet", index=False)
json.dump(meta, open(here / "demo_meta.json", "w"), indent=1, default=str)
print("saved")
