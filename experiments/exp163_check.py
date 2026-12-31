from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a,b=[pd.read_csv(r/f'exp{i}_cells.csv') for i in (163,162)]
keys=['split','method','panel','j','corrupted']
assert len(a)==11*8*120 and not a.duplicated(keys).any()
x,y=a.set_index(keys),b.set_index(keys)
ix=x.index.intersection(y.index)
assert len(ix)==11*5*120
cols=['n','near','positive','first','tp','fp','near_fp','first_lost','queries','acquisitions','passed']
pd.testing.assert_frame_equal(x.loc[ix,cols],y.loc[ix,cols])
assert ((100*a.fp<=a.n)&(100*a.near_fp<=a.near)&(100*(a.fp-a.near_fp)<=a.n-a.near)).equals(a.passed)
for _,z in a.groupby(['split','panel','j','corrupted']):
    t=z.set_index('method')
    base=t.loc['level75']
    u=t.loc[['margin','trend','combined']]
    assert (u.acquisitions==base.acquisitions).all()
    assert (base.first_lost-u.first_lost==u.gain).all() and not u.loss.any()
    for k in ['gain','tp','fp']:
        assert u[k].max()==u.loc['combined',k] and u[k].min()>=base[k]
cases=pd.read_csv(r/'exp163_cases.csv')
assert len(cases)==4 and not cases[['margin','trend']].any().any()
s=pd.read_csv(r/'exp163_sensitivity.csv')
assert (s[s.rule=='combined'].gained==2).all()
print(a[a.split!='holdout'].groupby('method').passed.sum())
p=pd.read_csv(r/'exp163_summary.csv').query("split!='holdout'")
for col in ['first_lost','tp','fp']:
    q=p.pivot(index='split',columns='method',values=col)
    print(col,(q.combined-q.level75).tolist(),(q.combined-q.trend).tolist())
