"""Shared data and logic for the monitoring system (all pages import this module)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
WIN = pd.Timedelta("10min")
METHODS = {"combined": "Combined alarm rule", "ama": "AMA (current + last readings)", "current": "Current readings only"}
COLORS = {"Combined alarm rule": "#2f6fd6", "AMA (current + last readings)": "#e0803a", "Current readings only": "#8a8f98"}
GROUP_OF = {}


@st.cache_data
def load():
    meta = json.loads((HERE / "demo_meta.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(HERE / "demo_runs.parquet")
    cal = pd.read_parquet(HERE / "demo_calib.parquet")
    return meta, df, cal


def groups():
    meta, _, _ = load()
    return meta["meta"]["groups"]


def sensor_group(sensor):
    for g, cols in groups().items():
        if sensor in cols:
            return g
    return ""


def nice(sensor):
    return sensor.replace("_mean", "").replace("_std", " (variation)").replace("_", " ")


def _combined_thresholds(pc_cur, pc_his, n_allowed, share):
    """Same rule as the thesis (experiments/exp32_split_selected.py): share the false-alarm budget between the
    current-readings model and the history model, then shrink both until the calibration normals stay in budget."""
    sc, sh = np.sort(pc_cur)[::-1], np.sort(pc_his)[::-1]
    for scale in np.linspace(1, 0, 201):
        k_c = int(np.floor(n_allowed * share * scale)); k_h = int(np.floor(n_allowed * (1 - share) * scale))
        t_c = sc[k_c] if k_c < len(sc) else -np.inf
        t_h = np.inf if share == 1.0 else (sh[k_h] if k_h < len(sh) else -np.inf)
        if ((pc_cur > t_c) | (pc_his > t_h)).sum() <= n_allowed:
            return t_c, t_h
    return np.inf, np.inf


@st.cache_data
def run(event, seed, fa_per_day=1.0):
    """One test period (one leak, one inspection schedule) with alarms at the chosen false-alarm budget.
    Thresholds are always set on the calibration normals from before the test period, never on test data."""
    meta, df, cal = load()
    r = meta["runs"][f"{event}_{seed}"]
    d = df[(df.event == event) & (df.seed == seed)].drop(columns=["event", "seed"]).reset_index(drop=True)
    c = cal[(cal.event == event) & (cal.seed == seed)]
    n = len(c); rate = min(1.0, fa_per_day * r["cal_days"] / n)
    if fa_per_day == 1.0:
        thr = dict(current=r["thr"]["current"], ama=r["thr"]["ama"], combined=tuple(r["thr"]["combined"]))
    else:
        tc, th = _combined_thresholds(c.score_current.to_numpy(), c.score_history.to_numpy(),
                                      int(round(fa_per_day * r["cal_days"])), r["share"])
        thr = dict(current=float(np.quantile(c.score_current, 1 - rate, method="higher")),
                   ama=float(np.quantile(c.score_ama, 1 - rate, method="higher")), combined=(tc, th))
    tc, th = thr["combined"]
    d["alarm_current"] = d.score_current > thr["current"]
    d["alarm_ama"] = d.score_ama > thr["ama"]
    d["alarm_cur_part"] = d.score_current > tc
    d["alarm_his_part"] = d.score_history > th
    d["alarm_combined"] = d.alarm_cur_part | d.alarm_his_part
    d["risk_current"] = _ratio(d.score_current, thr["current"])
    d["risk_ama"] = _ratio(d.score_ama, thr["ama"])
    d["risk_combined"] = np.maximum(_ratio(d.score_current, tc), _ratio(d.score_history, th))
    leak = (pd.Timestamp(r["leak"][0]), pd.Timestamp(r["leak"][1]))
    return d, dict(r, thr=thr, leak=leak)


def _ratio(score, thr):
    score = np.asarray(score, float)
    if np.isposinf(thr):
        return np.zeros_like(score)
    if np.isneginf(thr) or thr <= 0:
        return np.full_like(score, 10.0)
    return score / thr


def status_of(risk):
    if risk >= 1:
        return "Alarm", ":material/error:", "red"
    if risk >= 0.5:
        return "Watch", ":material/warning:", "orange"
    return "Normal", ":material/check_circle:", "green"


def episodes(d, method, until=None, gap=pd.Timedelta("30min")):
    """Merge alarming inspections that are less than `gap` apart into alarm episodes."""
    a = d[d[f"alarm_{method}"]] if until is None else d[d[f"alarm_{method}"] & (d.time <= until)]
    rows, cur = [], None
    for _, x in a.iterrows():
        if cur is not None and x.time - cur["end"] <= gap:
            cur["end"] = x.time; cur["n"] += 1; cur["peak"] = max(cur["peak"], x[f"risk_{method}"])
            cur["leak"] |= bool(x.leak); cur["cur"] |= bool(x.get("alarm_cur_part", False)); cur["his"] |= bool(x.get("alarm_his_part", False))
        else:
            if cur is not None:
                rows.append(cur)
            cur = dict(start=x.time, end=x.time, n=1, peak=x[f"risk_{method}"], leak=bool(x.leak),
                       cur=bool(x.get("alarm_cur_part", False)), his=bool(x.get("alarm_his_part", False)))
    if cur is not None:
        rows.append(cur)
    e = pd.DataFrame(rows, columns=["start", "end", "n", "peak", "leak", "cur", "his"])
    e["end"] = e["end"] + WIN
    return e


def detection(d, info, method, until=None):
    """Minutes from the reported leak start to the first alarm inside the leak, and false alarms (normal windows)."""
    x = d if until is None else d[d.time <= until]
    al = x[f"alarm_{method}"]; hit = x[al & x.leak]
    delay = max((hit.time.iloc[0] + WIN - info["leak"][0]).total_seconds() / 60, 0) if len(hit) else None
    return delay, int((al & (x.label == 0)).sum())


def sidebar():
    """Controls shared by every page. Widget values live in st.session_state, so every page sees the same state."""
    st.sidebar.caption("Machine")
    st.sidebar.markdown("**Metro train air compressor (APU)**  \nMetroPT-3, Porto metro, 2020")
    event = st.sidebar.selectbox("Test period", ["F2", "F3", "F4"], index=1, key="event",
                                 format_func=lambda e: {"F2": "May 2020 (leak F2)", "F3": "June 2020 (leak F3)",
                                                        "F4": "July 2020 (leak F4)"}[e])
    seed = st.sidebar.selectbox("Inspection schedule", list(range(5)), key="seed", format_func=lambda s: f"Schedule {s + 1}")
    method = st.sidebar.selectbox("Alarm rule", list(METHODS), key="method", format_func=METHODS.get)
    fa = st.sidebar.select_slider("Alarm sensitivity (false alarms per day allowed)", [0.5, 1.0, 2.0, 5.0], value=1.0,
                                  key="fa", help="Set on normal data from before the test period. The thesis uses 1 per day.")
    d, info = run(event, seed, fa)
    lo, hi = d.time.min().to_pydatetime(), d.time.max().to_pydatetime()
    default = min(max(info["leak"][0] + pd.Timedelta("3h"), d.time.min()), d.time.max()).to_pydatetime()
    clock = st.sidebar.slider("System clock", min_value=lo, max_value=hi, value=default,
                              step=WIN.to_pytimedelta(), format="MMM D, HH:mm", key=f"clock_{event}_{seed}",
                              help="Replay time. Everything in the system shows what was known at this moment.")
    st.sidebar.caption(":material/history: Replay of recorded data, not a live connection. Models are trained only on "
                       "data from before the test period.")
    return dict(event=event, seed=seed, method=method, fa=fa, d=d, info=info, clock=pd.Timestamp(clock), lo=lo, hi=hi)
