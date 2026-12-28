"""Check archived metrics, source selection, mixture arithmetic and decisions."""
from exp127 import np, pd, r, pairs, blend, expit

x=np.linspace(-30,30,301)
for w in (0,.1,.5,1):
    np.testing.assert_allclose(expit(blend(x,-x,w)),(1-w)*expit(x)+w*expit(-x),atol=1e-14)
grid=pd.read_csv(r/'exp127_source.csv')
np.testing.assert_allclose(grid.weight,np.arange(21)/20)
m=pd.read_csv(r/'exp127_masks.csv').set_index(['cohort','seed']).sort_index()
old=pd.read_csv(r/'exp121_masks.csv').set_index(['cohort','seed']).sort_index()
assert len(m)==26 and m.index.is_unique and m.index.equals(old.index)
assert (m.weight==grid.loc[grid.source_ap.idxmax(),'weight']).all() and m.weight.iloc[0]==.1
for k in ['flags','routed','unshifted','sequential']:
    np.testing.assert_allclose(m[k],old[k],rtol=0,atol=1e-10)
d=pd.read_csv(r/'exp127_summary.csv')
assert len(d)==56 and np.isfinite(d.iloc[:,3:]).all().all()
assert (d.lower<=d.upper).all()
for cohort,g in m.groupby(level=0):
    a=d[d.cohort==cohort]
    assert list(zip(a.method,a.control))==pairs
    for v in a.itertuples():
        np.testing.assert_allclose([v.score,v.reference,v.gain],
            [g[v.method].mean(),g[v.control].mean(),(g[v.method]-g[v.control]).mean()],atol=1e-12)
    print(cohort, *['%.5f'%g[k].mean() for k in ('routed','equal','constant')], list(a.control[:5][a.lower[:5]>0]))
