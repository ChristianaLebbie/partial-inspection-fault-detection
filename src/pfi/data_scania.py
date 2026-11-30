"""SCANIA Component X loader (Kharazian et al., Scientific Data 2025; CC BY 4.0), in the same form as load_cmapss.

Files (data/scania/): train_operational_readouts.csv, train_specifications.csv, train_tte.csv.
Each readout of a truck has 105 feature columns from 14 anonymised variables: 6 histograms (bin columns named
<variable>_<bin>) and 8 numerical counters (<variable>_0). time_step is the time in use (relative, not a calendar
date). Native missingness is below 1% per column, so it is left as it is (NaN).

Label: a readout is 1 if the truck was repaired during the study and the readout falls within `window` time steps
of the repair (length_of_study_time_step - time_step <= window), else 0. Trucks never repaired are all 0.
The study uses a fixed random sample of trucks, drawn once with the same repair share as the full data
(about 9.6% of trucks repaired), large enough to give about `target_rows` readouts.

Inspection groups: the 14 variables are split into three fixed groups, A, B and C, as the three ways an inspection
can report (a route-based inspection reads only some variables). All bins of one histogram stay together. The split
follows the order of the variable identifiers, so it does not depend on the labels or on any model.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .data import Dataset

DATA = Path(__file__).resolve().parents[2] / "data" / "scania"
HIST = ["167", "272", "291", "158", "459", "397"]
COUNT = ["171", "666", "427", "837", "309", "835", "370", "100"]
GROUP_OF = {"A": ["167", "272", "291", "171", "666"], "B": ["158", "459", "427", "837", "309"], "C": ["397", "835", "370", "100"]}


def load_scania(target_rows: int = 100_000, window: int = 24, sample_seed: int = 0) -> Dataset:
    path = DATA / "train_operational_readouts.csv"
    tte = pd.read_csv(DATA / "train_tte.csv")
    spec = pd.read_csv(DATA / "train_specifications.csv")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    feats = [c for c in header if c not in ("vehicle_id", "time_step")]
    var = lambda c: c.split("_")[0]
    expected = set(HIST + COUNT); found = {var(c) for c in feats}
    assert found == expected, f"unexpected variables: {sorted(found ^ expected)}"
    # pass 1 (memory-light): rows per truck, from the id column only
    counts = pd.read_csv(path, usecols=["vehicle_id"], dtype={"vehicle_id": "int32"})["vehicle_id"].value_counts()
    # fixed truck sample, random order, until about target_rows readouts
    r = np.random.default_rng(sample_seed)
    tte = tte.set_index("vehicle_id")
    vids = tte.index.intersection(counts.index)
    order = r.permutation(np.sort(vids.to_numpy()))
    cum = counts.reindex(order).cumsum().to_numpy()
    keep = order[: int(np.searchsorted(cum, target_rows)) + 1]
    keep_set = set(keep.tolist())
    # pass 2: read in chunks, keep the sampled trucks only, store features as float32
    dtypes = {"vehicle_id": "int32", "time_step": "float32", **{c: "float32" for c in feats}}
    parts = []
    for ch in pd.read_csv(path, dtype=dtypes, chunksize=100_000):
        parts.append(ch[ch["vehicle_id"].isin(keep_set)])
    ro = pd.concat(parts, ignore_index=True); del parts
    ro = ro[ro["vehicle_id"].isin(keep)].sort_values(["vehicle_id", "time_step"]).reset_index(drop=True)
    ro = ro.merge(tte[["length_of_study_time_step", "in_study_repair"]], left_on="vehicle_id", right_index=True, how="left")
    gap = ro["length_of_study_time_step"] - ro["time_step"]
    y = ((ro["in_study_repair"] == 1) & (gap <= window)).astype(int).to_numpy()
    groups = {g: [c for c in feats if var(c) in vs] for g, vs in GROUP_OF.items()}
    assert sorted(sum(groups.values(), [])) == sorted(feats)
    sp = spec.set_index("vehicle_id").reindex(ro["vehicle_id"]).reset_index(drop=True)
    static = pd.DataFrame({c: pd.factorize(sp[c].astype(str), sort=True)[0].astype(float) for c in sp.columns if c.lower().startswith("spec")})
    return Dataset(name="SCANIA Component X", X=ro[feats].astype("float32").reset_index(drop=True), y=y,
                   unit=ro["vehicle_id"].to_numpy(), order=ro["time_step"].to_numpy().astype(np.int64), static=static, groups=groups,
                   meta=dict(window=window, n_vehicles=len(keep), repaired=int(tte.loc[keep, "in_study_repair"].sum()),
                             time_to_repair=gap.to_numpy()))
