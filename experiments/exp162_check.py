"""Reconcile baseline, resource use and time order."""
from exp162 import trajectory, np, pd, r
z=np.arange(360,dtype=float).reshape(30,12)
u=np.repeat([1,2],15)
s=np.resize(list('ABC'),30)
a=trajectory(z,u,s)
z[10:15]+=123
b=trajectory(z,u,s)
np.testing.assert_allclose(a[:10],b[:10])
np.testing.assert_allclose(a[15:],b[15:])
np.testing.assert_allclose(a[0,4:12],np.full(8,np.nan))
a,b=[pd.read_csv(r/f'exp{i}_cells.csv') for i in (162,161)]
keys=['split','method','panel','j','corrupted']
assert len(a)==11*11*120 and not a.duplicated(keys).any()
x,y=a.set_index(keys),b.set_index(keys)
ix=x.index.intersection(y.index)
assert len(ix)==11*5*120
pd.testing.assert_frame_equal(x.loc[ix,y.columns],y.loc[ix])
assert ((100*a.fp<=a.n)&(100*a.near_fp<=a.near)&(100*(a.fp-a.near_fp)<=a.n-a.near)).equals(a.passed)
for _,z in a.groupby(['split','panel','j','corrupted']):
    t=z.set_index('method')
    base=t.loc['extra75']
    u=t.drop(['ordered','maximum','tilt950'])
    assert (u.acquisitions==8*base.queries).all()
    assert (base.first_lost-u.first_lost==u.gain-u.loss).all()
    assert not u.drop(['trend_only','both50']).loss.any()
print(a[a.split=='holdout'].groupby('method')[['gain','loss','tp','fp','acquisitions']].sum())
print(a[a.split!='holdout'].groupby('method').passed.sum())
