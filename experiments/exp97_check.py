"""Recalculate the sign probabilities and ordinary-stack AP independently."""
from math import comb
from exp91 import np,pd,r,ap,load_cmapss

d=pd.read_csv(r/'exp97_schedules.csv')
tests=pd.read_csv(r/'exp97_tests.csv')
assert d.schedule.tolist()==list(range(97000,97020))
assert tests.control.tolist()==['stack','generic']
groups=list(load_cmapss('FD004').groups)
with np.load(r/'predictions/exp97_fd004.npz') as z:
    ids=z['ids']
    final=np.loadtxt(r.parent/'data/exp64_external/RUL_FD004.txt')
    remaining=pd.Series(ids).groupby(ids).cumcount(ascending=False).values+final[ids-1]
    p,g=z['p'],z['g']
    for i,seed in enumerate(d.schedule):
        expected=np.random.default_rng(seed).choice(groups,len(ids),p=[1/len(groups)]*len(groups))
        np.testing.assert_array_equal(g[i],expected)
        assert abs(ap(remaining<=30,p[i])-d['stack'][i])<1e-12
for row in tests.itertuples():
    diff=d.full-d[row.control]
    assert abs(diff.mean()-row.delta)<1e-12
    n=int((diff!=0).sum())
    w=int((diff>0).sum())
    assert (n,w)==(row.non_ties,row.wins)
    tail=sum(comb(n,j) for j in range(min(w,n-w)+1))/2**n
    assert abs(min(1,4*tail)-row.adjusted_sign_p)<1e-12
    assert row.lower<=row.upper
    print(row.control,'min / max AP difference',diff.min(),diff.max())
print('Schedule, baseline, paired mean and exact sign checks passed.')
