"""Cross-check all cohort summaries and the FD002 replay."""
from pathlib import Path
import numpy as np
import pandas as pd

r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp121_masks.csv')
b=pd.read_csv(r/'exp121_summary.csv')
assert len(a)==26 and len(b)==16
assert not a.duplicated(['cohort','seed']).any()
assert not b.duplicated(['cohort','control']).any()
assert set(b.control)=={'routed','sequential'}
assert a.cohort.nunique()==8
assert np.isfinite(b.select_dtypes('number')).all().all()
for col in ('sequential','fixed','routed'):
    assert a[col].between(0,1).all()
g=a[a['flags']==0]
np.testing.assert_array_equal(g.routed,g.sequential)
for row in b.itertuples():
    g=a[a.cohort==row.cohort]
    k=row.control
    assert len(g)==row.masks and g.engines.eq(row.engines).all()
    assert row.lower<=row.upper and row.wins==(g.fixed>g[k]).sum()
    assert row.flags==g['flags'].sum()
    np.testing.assert_allclose([row.fixed,row.comparator,row.gain],
        [g.fixed.mean(),g[k].mean(),(g.fixed-g[k]).mean()],atol=1e-12,rtol=0)
cols=['seed','fixed','sequential']
np.testing.assert_allclose(a[a.cohort=='fd002_test'][cols],
    pd.read_csv(r/'exp120_masks.csv')[cols],atol=1e-12,rtol=0)
print('Verified 26 mask comparisons, 16 summaries and FD002 replay.')
d=pd.read_csv(r/'exp121_diagnostic.csv')
assert len(d)==16 and not d.duplicated(['cohort','control']).any()
assert set(d.control)=={'sequential','unshifted'}
for row in d.itertuples():
    g=a[a.cohort==row.cohort]
    assert row.lower<=row.upper
    np.testing.assert_allclose([row.routed,row.reference,row.gain],
        [g.routed.mean(),g[row.control].mean(),(g.routed-g[row.control]).mean()],atol=1e-12,rtol=0)
print('Verified 16 exploratory contrasts.')
