"""Eligibility screening and prospective planning only. No new performance scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

root = Path(__file__).resolve().parents[1]
out = root / "results"
data = root / "data"
rows = []
for number in range(1, 5):
    for split in ("train", "test"):
        folder = data / ("cmapss" if split == "train" else "exp64_external")
        name = f"FD00{number}"
        x = np.loadtxt(folder / f"{split}_{name}.txt")
        assert x.shape[1] == 26 and np.isfinite(x).all()
        ids = x[:, 0].astype(int) - 1
        n = ids.max() + 1
        assert np.all(np.bincount(ids) > 0)
        end = np.zeros(n) if split == "train" else np.loadtxt(folder / f"RUL_{name}.txt")
        assert end.shape == (n,)
        # First setting rounds to zero at sea level. Reject whole mixed histories.
        sea = np.bincount(ids, weights=np.abs(np.rint(x[:, 2]))) == 0
        rows.append(dict(dataset=name, split=split, engines=n,
                         sea_only=sea.sum(), sea_positive=(sea & (end <= 30)).sum(),
                         single_hpc_protocol=number in (1, 2)))
screen = pd.DataFrame(rows)
print(screen.to_string(index=False))
assert list(screen.sea_only)==[100,100,0,0,100,100,0,0]
screen.to_csv(out / "exp111_screen.csv", index=False)

# Hypothetical planning scenarios, independent of prior model scores.
# At least 95% marginal power each gives >=90% joint by union bound.
rows = []
for standardized_gain in (.1, .15, .2, .25, .3):
    z = norm.ppf(.995)
    n = int(np.ceil(((z + norm.ppf(.95)) / standardized_gain)**2))
    power = norm.cdf(np.sqrt(n)*standardized_gain-z)
    assert 2*power-1 >= .9
    rows.append(dict(assumed_standardized_gain=standardized_gain,
                     new_engines_per_set=n, total_disjoint=2*n,
                     nominal_joint_power_floor=2*power-1))
plan = pd.DataFrame(rows)
print(plan.to_string(index=False))
plan.to_csv(out / "exp111_design.csv", index=False)
