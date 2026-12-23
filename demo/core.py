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
EVENT_NAMES = {"F2": "May 2020 (leak F2)", "F3": "June 2020 (leak F3)", "F4": "July 2020 (leak F4)"}


@st.cache_data
def load():
    meta = json.loads((HERE / "demo_meta.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(HERE / "demo_runs.parquet")
    cal = pd.read_parquet(HERE / "demo_calib.parquet")
    return meta, df, cal


def groups():
    return load()[0]["meta"]["groups"]


def sensors():
    return [s for cols in groups().values() for s in cols]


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
    # Current readings only and the combined rule use the same threshold procedure (thesis Section 4.14), so they are
    # compared on equal terms; current-only is the combined rule with the whole budget on the current model.
    n_allowed = int(round(fa_per_day * r["cal_days"]))
    pcur, phis = c.score_current.to_numpy(), c.score_history.to_numpy()
    cur_thr = _combined_thresholds(pcur, phis, n_allowed, 1.0)[0]
    if fa_per_day == 1.0:
        thr = dict(current=cur_thr, ama=r["thr"]["ama"], combined=tuple(r["thr"]["combined"]))
    else:
        tc, th = _combined_thresholds(pcur, phis, n_allowed, r["share"])
        thr = dict(current=cur_thr, ama=float(np.quantile(c.score_ama, 1 - rate, method="higher")), combined=(tc, th))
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


def status_of(risk, alarm=False):
    if alarm or risk >= 1:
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
            cur["leak"] |= bool(x.leak); cur["cur"] |= bool(x.alarm_cur_part); cur["his"] |= bool(x.alarm_his_part)
        else:
            if cur is not None:
                rows.append(cur)
            cur = dict(start=x.time, end=x.time, n=1, peak=x[f"risk_{method}"], leak=bool(x.leak),
                       cur=bool(x.alarm_cur_part), his=bool(x.alarm_his_part))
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


# ------------------------------------------------------------------ scoring one inspection with the trained models
@st.cache_resource
def booster(event, seed, kind):
    import xgboost as xgb
    b = xgb.Booster(); b.load_model(str(HERE / "models" / f"{event}_{seed}_{kind}.ubj"))
    return b


def score_inspection(event, seed, row, measured_groups, info):
    """Score one inspection as if only `measured_groups` had been measured now. The last earlier readings (history)
    are what the system knew before this inspection, so they do not change. Returns scores and alarm decisions."""
    import xgboost as xgb
    meas = {s for g in measured_groups for s in groups()[g]}
    cur = {s: (float(row[f"true_{s}"]) if s in meas else np.nan) for s in sensors()}
    fc = info["train"]["features_current"]; fa = info["train"]["features_ama"]
    xc = pd.DataFrame([[cur[c] for c in fc]], columns=fc)
    xa = pd.DataFrame([[cur[c] if c in cur else float(row[c]) for c in fa]], columns=fa)
    p_cur = float(booster(event, seed, "current").predict(xgb.DMatrix(xc))[0])
    p_ama = float(booster(event, seed, "ama").predict(xgb.DMatrix(xa))[0])
    p_his = float(booster(event, seed, "history").predict(xgb.DMatrix(xa))[0])
    t = info["thr"]; tc, th = t["combined"]
    return {
        "current": dict(score=p_cur, threshold=t["current"], alarm=p_cur > t["current"]),
        "ama": dict(score=p_ama, threshold=t["ama"], alarm=p_ama > t["ama"]),
        "combined": dict(score=max(_ratio(p_cur, tc).item(), _ratio(p_his, th).item()), threshold=1.0,
                         alarm=(p_cur > tc) or (p_his > th)),
    }


# ------------------------------------------------------------------ demo scenarios (start page)
@st.cache_data
def scenarios():
    """Moments in the recorded data that show the system's key behaviour, found from the data (not hand-picked)."""
    d, info = run("F3", 0, 1.0)
    la, lb = info["leak"]
    first = d[d.alarm_combined & d.leak].time.min()
    out = {"before": ("F3", 0, la - pd.Timedelta("30min")), "alarm": ("F3", 0, first),
           "compare": ("F3", 0, min(lb, d.time.max()))}
    # an inspection inside a leak where the pressures were NOT measured, AMA alarms and current readings do not
    for ev in ["F3", "F2", "F4"]:
        for sd in range(5):
            dd, _ = run(ev, sd, 1.0)
            x = dd[dd.leak & dd.alarm_ama & ~dd.alarm_current & ~dd.measured.str.contains("Pressures", regex=False)]
            if len(x):
                out["history"] = (ev, sd, x.time.iloc[0])
                return out
    out["history"] = out["alarm"]
    return out


JUMPS = {"Before the leak": ("before", "app_pages/monitor.py"),
         "Alarm fires": ("alarm", "app_pages/monitor.py"),
         "History catches the leak": ("history", "app_pages/inspection.py"),
         "Full leak replay": ("compare", "app_pages/replay.py")}


def set_scenario(event, seed, clock):
    """Button callback: set the shared controls to a scenario (callbacks run before the widgets are drawn)."""
    st.session_state["event"] = event; st.session_state["seed"] = seed
    st.session_state["pending_clock"] = (event, seed, pd.Timestamp(clock).to_pydatetime())
    st.session_state["playing"] = False


# ------------------------------------------------------------------ shared sidebar
def sidebar():
    """Controls shared by every page. Widget values live in st.session_state, so every page sees the same state."""
    for k, v in {"playing": False, "event": "F3", "seed": 0, "method": "combined", "fa": 1.0, "speed": 1}.items():
        st.session_state.setdefault(k, v)          # defaults in one place (scenario buttons also set these keys)
    if st.session_state.pop("stop_play", False):
        st.session_state["playing"] = False
    sb = st.sidebar
    with sb.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**APU-01** · air compressor")
        jump = st.menu_button("Jump to", list(JUMPS), key="jump", icon=":material/bolt:", type="tertiary")
    jump = st.session_state.pop("guided_jump", None) or jump
    if jump:
        ev, sd, t = scenarios()[JUMPS[jump][0]]
        st.session_state.update(method="combined", fa=1.0)
        st.session_state.pop(f"insp_{ev}_{sd}_{t:%Y%m%d%H%M}", None)
        set_scenario(ev, sd, t)
        st.switch_page(JUMPS[jump][1])
    status_slot, clock_slot = sb.container(), sb.container()
    with sb.expander("Settings", icon=":material/tune:"):
        event = st.selectbox("Test period", ["F2", "F3", "F4"], key="event", format_func=EVENT_NAMES.get)
        seed = st.selectbox("Inspection schedule", list(range(5)), key="seed", format_func=lambda s: f"Schedule {s + 1}")
        method = st.selectbox("Alarm rule", list(METHODS), key="method", format_func=METHODS.get)
        fa = st.select_slider("False alarms per day allowed", [0.5, 1.0, 2.0, 5.0], key="fa")
    sb = clock_slot
    d, info = run(event, seed, fa)
    lo, hi = d.time.min().to_pydatetime(), d.time.max().to_pydatetime()
    key = f"clock_{event}_{seed}"
    pend = st.session_state.pop("pending_clock", None)
    if pend and pend[0] == event and pend[1] == seed:
        st.session_state[key] = min(max(pend[2], lo), hi)
    if key not in st.session_state:
        st.session_state[key] = min(max(info["leak"][0] - pd.Timedelta("2h"), d.time.min()), d.time.max()).to_pydatetime()
    clock = sb.slider("System clock", min_value=lo, max_value=hi, step=WIN.to_pytimedelta(), format="MMM D, HH:mm",
                      key=key)
    with sb.container(horizontal=True, vertical_alignment="center"):
        st.toggle("Play", key="playing")
        st.selectbox("Speed", [1, 3, 6], key="speed", format_func=lambda k: f"{k * 10} min/s", label_visibility="collapsed")
    clock = pd.Timestamp(clock)
    now = d[d.time <= clock]
    if len(now):
        last = now.iloc[-1]
        state, icon, color = status_of(float(last[f"risk_{method}"]), bool(last[f"alarm_{method}"]))
        status_slot.badge(f"{state} · {clock:%b %d, %H:%M}", icon=icon, color=color, width="stretch")
    st.sidebar.badge("Replay · MetroPT-3 recorded data", icon=":material/history:", color="gray")
    return dict(event=event, seed=seed, method=method, fa=fa, d=d, info=info, clock=clock, lo=lo, hi=hi, clock_key=key)


def player(ctx):
    """Advance the system clock while Play is on, one step per second. Only the timed fragment reruns advance the
    clock; a full app run (any click) does not, so the replay never races."""
    @st.fragment(run_every=1.0 if st.session_state.get("playing") else None)
    def _tick():
        if st.session_state.get("_full_run", True) or not st.session_state.get("playing"):
            return
        nxt = ctx["clock"] + WIN * st.session_state.get("speed", 1)
        if nxt >= pd.Timestamp(ctx["hi"]):
            st.session_state["stop_play"] = True
            nxt = pd.Timestamp(ctx["hi"])
        st.session_state["pending_clock"] = (ctx["event"], ctx["seed"], nxt.to_pydatetime())
        st.rerun(scope="app")
    st.session_state["_full_run"] = True
    _tick()
    st.session_state["_full_run"] = False
