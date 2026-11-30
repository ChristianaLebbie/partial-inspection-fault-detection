"""CARE to Compare wind-turbine SCADA data (Guck, Roelofs and Faulstich; Zenodo record 14006163, CC BY-SA 4.0).

Wind farm A (onshore, EDP open data): 5 turbines, 22 recordings, 11 labelled anomaly events leading to a fault
(transformer, gearbox, generator bearing, hydraulic group) and 11 normal events.

Preparation (read directly from the downloaded zip, nothing is extracted):
  * each recording (one turbine, about one year) is one unit for building history. Time stamps are anonymised
    separately per recording, so recordings of the same turbine cannot be joined; instead, every model is
    evaluated with cross-validation GROUPED BY TURBINE (meta['asset']), so no turbine appears in both training and
    test data;
  * event windows are taken from the row ids (event_start_id .. event_end_id), as the README defines them;
  * records are thinned to one per hour (minute 00), i.e. one inspection per hour;
  * only records in normal operation (status 0 or 2) are kept, so the status code cannot give the fault away;
    events whose window lies entirely in downtime therefore have no positive record;
  * a record is positive if it lies inside the window of a labelled ANOMALY event;
  * sensors: 10-minute averages of all non-angle, non-counter quantities (42 sensors) in three inspection groups:
      T  temperatures (thermal round),  E  electrical quantities,  M  mechanical and wind quantities.
"""
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .data import Dataset

ZIP = Path(__file__).resolve().parents[3] / "external_data" / "care" / "CARE_To_Compare.zip"
CACHE = Path(__file__).resolve().parents[2] / "data" / "care_farm{}_hourly_v2.pkl"


def _farm(farm):
    return zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(ZIP).read(f"Wind Farm {farm}.zip")))


def _group(desc, unit):
    d = desc.lower()
    if "temperature" in d:
        return "T"
    if any(k in d for k in ("current", "voltage", "power", "frequency", "phase displacement")):
        return "E"
    return "M"


def load_care(farm="A"):
    cache = Path(str(CACHE).format(farm))
    if cache.exists():
        return pd.read_pickle(cache)
    z = _farm(farm)
    ev = pd.read_csv(z.open(f"Wind Farm {farm}/event_info.csv"), sep=None, engine="python")
    fd = pd.read_csv(z.open(f"Wind Farm {farm}/feature_description.csv"), sep=None, engine="python")
    fd = fd[(~fd["is_angle"].astype(bool)) & (~fd["is_counter"].astype(bool))]
    fd = fd[~fd["unit"].astype(str).str.contains("Wh|VArh", regex=True)]          # cumulative energy counters
    sensors = [f"{s}_avg" for s in fd["sensor_name"]]
    groups = {"T": [], "E": [], "M": []}
    for s, d, u in zip(fd["sensor_name"], fd["description"], fd["unit"]):
        groups[_group(str(d), u)].append(f"{s}_avg")
    parts = []
    for _, e in ev.iterrows():
        d = pd.read_csv(z.open(f"Wind Farm {farm}/datasets/{e.event_id}.csv"), sep=None, engine="python",
                        usecols=lambda c: c in ["time_stamp", "asset_id", "id", "status_type_id"] + sensors)
        d["time_stamp"] = pd.to_datetime(d["time_stamp"])
        inwin = (d["id"] >= e.event_start_id) & (d["id"] <= e.event_end_id)
        d["y"] = (inwin & (e.event_label == "anomaly")).astype(int)
        d["in_event"] = inwin.astype(int)
        d["recording"] = int(e.event_id); d["event_label"] = e.event_label; d["event_desc"] = str(e.event_description)
        parts.append(d[d["time_stamp"].dt.minute == 0])
    df = pd.concat(parts, ignore_index=True)
    df = df[df["status_type_id"].isin([0, 2])].sort_values(["recording", "time_stamp"]).reset_index(drop=True)
    X = df[sensors].astype("float32").reset_index(drop=True)
    ds = Dataset(name=f"CARE wind farm {farm}", X=X, y=df["y"].to_numpy(), unit=df["recording"].to_numpy(),
                 order=df["time_stamp"].astype("int64").to_numpy() // 10**9, static=pd.DataFrame(index=X.index),
                 groups=groups,
                 meta=dict(asset=df["asset_id"].to_numpy(), time=df["time_stamp"].reset_index(drop=True),
                           in_event=df["in_event"].to_numpy(), event_label=df["event_label"].to_numpy(),
                           event_desc=df["event_desc"].to_numpy()))
    pd.to_pickle(ds, cache)
    return ds
