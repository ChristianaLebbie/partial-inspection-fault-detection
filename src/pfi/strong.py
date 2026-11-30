"""Strengthening study (for the papers; the thesis code in methods.py is unchanged).

New representations built on the same strictly-past history H (columns last_<sensor>, stale_<sensor>):

  * delta      : for every sensor measured now, the change since its last earlier reading (current - last);
                 missing when the sensor is not measured now or has no history. Idea: a sudden change at the
                 onset of a fault is visible immediately, while the last readings still cover unmeasured sensors.
  * ev_gate    : evidence-gated history. For each sensor, the evidence kept by its last earlier reading is
                 estimated on TRAINING records only, from records where the sensor is measured now and has a
                 last reading: E = S(last) / S(current), S(v) = 2|AUC(v, y) - 0.5|. History of a sensor is kept
                 only if E >= tau (default 0.5). This replaces the R^2 gate of Chapter 5 by the evidence measure.

All statistics use training rows only; labels are used only on training rows (as for any supervised model).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .methods import _cols, _ind
from .history import locf_impute


def delta(Xobs, H):
    D = pd.DataFrame(index=Xobs.index)
    for c in Xobs.columns:
        D[f"delta_{c}"] = Xobs[c].astype(float) - H[f"last_{c}"].astype(float)
    return D


def _sep(v, y):
    ok = ~np.isnan(v)
    if ok.sum() < 30 or len(np.unique(y[ok])) < 2:
        return np.nan
    return 2 * abs(roc_auc_score(y[ok], v[ok]) - 0.5)


def evidence_table(Xobs, H, y, rows):
    out = {}
    for c in Xobs.columns:
        x = Xobs[c].to_numpy(float)[rows]; h = H[f"last_{c}"].to_numpy(float)[rows]; yy = y[rows]
        ok = ~np.isnan(x) & ~np.isnan(h)
        s_cur, s_last = _sep(np.where(ok, x, np.nan), yy), _sep(np.where(ok, h, np.nan), yy)
        out[c] = dict(S_current=s_cur, S_last=s_last,
                      E=(s_last / s_cur) if (s_cur and not np.isnan(s_cur) and s_cur > 0.02) else np.nan)
    return pd.DataFrame(out).T


def kept_sensors(Xobs, H, y, rows, tau=0.5):
    t = evidence_table(Xobs, H, y, rows)
    # a sensor whose current value carries (almost) no single-sensor separation is kept: the evidence ratio is
    # undefined there, and the classifier can still use the reading in combination with other sensors
    return [c for c in Xobs.columns if np.isnan(t.loc[c, "E"]) or t.loc[c, "E"] >= tau]


AGE_BUCKETS = [(1, 1), (2, 3), (4, 10), (11, 10**9)]


def age_gate(Xobs, H, y, rows, tau=0.5, min_n=30):
    """Sensor-and-age evidence gate: for every sensor and age bucket, the evidence kept by the last reading
    (E = S(last) / S(current) on training rows where the sensor is measured now and its last reading has that age)
    decides whether last readings of that age are kept. Buckets with too few training pairs, or where the current
    value itself separates faults by almost nothing, are kept (decision undefined)."""
    G = pd.DataFrame(index=H.index)
    for c in Xobs.columns:
        x = Xobs[c].to_numpy(float); h = H[f"last_{c}"].to_numpy(float); a = H[f"stale_{c}"].to_numpy(float)
        keep = np.ones(len(h), bool)
        for lo, hi in AGE_BUCKETS:
            inb = (a >= lo) & (a <= hi)
            tr = rows[inb[rows] & ~np.isnan(x[rows]) & ~np.isnan(h[rows])]
            if len(tr) < min_n:
                continue
            s_cur, s_last = _sep(x[tr], y[tr]), _sep(h[tr], y[tr])
            if np.isnan(s_cur) or s_cur <= 0.02 or np.isnan(s_last):
                continue
            if s_last / s_cur < tau:
                keep[inb] = False
        G[f"last_{c}"] = np.where(keep, h, np.nan)
    return G


def build_strong(method, Xobs, H, static, y, tr, tau=0.5):
    if method == "ev_age_gate":
        return pd.concat([Xobs, age_gate(Xobs, H, y, tr, tau), static], axis=1)
    s = list(Xobs.columns)
    if method == "ama_delta":
        F = [Xobs, _cols(H, "last", s), delta(Xobs, H)]
    elif method == "locf_ind_delta":
        F = [locf_impute(Xobs, H, "last"), _ind(Xobs), delta(Xobs, H)]
    elif method in ("ev_gate", "ev_gate_delta"):
        keep = kept_sensors(Xobs, H, y, tr, tau)
        F = [Xobs, _cols(H, "last", keep)]
        if method == "ev_gate_delta":
            F.append(delta(Xobs, H))
    else:
        raise ValueError(method)
    return pd.concat(F + [static], axis=1)
