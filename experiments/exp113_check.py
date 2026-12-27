"""Cross-check both comparisons, offsets, unchanged routing and empirical gains."""
from pathlib import Path
import numpy as np
import pandas as pd

r = Path(__file__).resolve().parents[1] / "results"
keys = ["batch", "cohort"]
for prefix in ("exp113", "exp113_proxy"):
    grid = pd.read_csv(r / f"{prefix}_source.csv")
    np.testing.assert_array_equal(grid.offset, np.arange(-8, 8.01, .25))
    assert grid.source_ap.between(0,1).all() and grid.source_ap.nlargest(2).diff().iloc[1] < 0
    best = grid.loc[grid.source_ap.idxmax(), "offset"]
    d = pd.concat([pd.read_csv(r / f"{prefix}_{i}.csv") for i in (104,103)])
    assert len(d) == 200 and not d.duplicated(keys+["schedule"]).any()
    assert (d.schedule // 1000 == d.batch).all()
    if prefix == "exp113":
        reference = d
    else:
        pd.testing.assert_frame_equal(d.drop(columns="learned"),reference.drop(columns="learned"))
    if best == 0:
        np.testing.assert_allclose(d.prior,d.learned,atol=1e-12,rtol=0)
    zero = d["flags"] == 0
    np.testing.assert_allclose(d.fixed[zero],d.learned[zero],atol=1e-12,rtol=0)
    g = d.groupby(keys)
    s = pd.read_csv(r / f"{prefix}_summary.csv").set_index(keys).sort_index()
    assert len(s)==10 and g.size().eq(20).all() and s.offset.eq(best).all()
    assert np.isfinite(s.values).all() and (s.lower995<=s.upper995).all()
    for k in ["prior","fixed","learned"]:
        np.testing.assert_allclose(s[k],g[k].mean(),rtol=0,atol=1e-12)
    for k in ["flags","positives"]:
        np.testing.assert_array_equal(s[k],g[k].sum())
    np.testing.assert_allclose(s.gain,s.fixed-s.learned,atol=1e-12)
    print(prefix,best)
    print(s[["gain","lower995","upper995"]].round(7))
# A naturally unused route makes every offset observationally equivalent.
# Two possible target labels reverse preference for the fixed adjustment.
from sklearn.metrics import average_precision_score as ap
ordinary = np.array([1.,0.])
for b in [-8,0,.25,2,8]:
    assert ap([1,0],ordinary-b)==1
fixed = np.array([-1.,0.])
assert ap([1,0],ordinary)>ap([1,0],fixed)
assert ap([0,1],ordinary)<ap([0,1],fixed)
print("Checks passed")
