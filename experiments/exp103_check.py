"""Separate verification of the FD002-only schedule comparison."""
from math import comb
from exp91 import np,pd,r,ap

d=pd.read_csv(r/'exp103_schedules.csv')
z=pd.read_csv(r/'exp103_tests.csv')
assert len(d)==100 and len(z)==5 and z.cohort.nunique()==5
assert set(z.cohort)=={'fd001','fd003','phm08','fd001_test','fd003_test'}
for row in z.itertuples():
    g=d[d.cohort==row.cohort]
    assert sorted(g.schedule)==list(range(103000,103020))
    diff=g.full-g['stack']
    np.testing.assert_allclose(diff,g.delta,atol=1e-12)
    np.testing.assert_allclose([row.stack,row.full,row.delta],[g['stack'].mean(),g.full.mean(),diff.mean()],atol=1e-12)
    n=int((diff!=0).sum())
    wins=int((diff>0).sum())
    assert (row.wins,row.nonties)==(wins,n)
    adj=min(1.,10*sum(comb(n,k) for k in range(min(wins,n-wins)+1))/2**n)
    assert abs(adj-row.adjusted_sign_p)<1e-12
    assert row.lower<=row.upper
for seed in range(103000,103020):
    with np.load(r/f'predictions/exp103_{seed}.npz') as q:
        panel,ids,p,t=[q[k] for k in ('panel','ids','p','t')]
    for i,name in enumerate(['fd001','fd003','phm08','fd001_test','fd003_test']):
        ix=panel==i
        u=ids[ix]-1000*i-1
        end=np.r_[np.diff(u)!=0,True]
        final=np.zeros(end.sum()) if i<3 else np.loadtxt(r.parent/f'data/exp64_external/RUL_{name[:5].upper()}.txt')
        y=(final[u]+t[ix][end][u]-t[ix]<=30)
        g=d[(d.cohort==name)&(d.schedule==seed)]
        assert abs(ap(y,p[ix])-g['stack'].iloc[0])<1e-12
print('All 100 baselines, paired differences, means and adjusted sign tests verified.')
