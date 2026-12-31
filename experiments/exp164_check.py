from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a,b=[pd.read_csv(r/f'exp{i}_cells.csv') for i in (164,163)]
keys=['split','method','panel','j','corrupted']
assert len(a)==11*9*120 and not a.duplicated(keys).any()
x,y=[z[z.method.isin(['ordered','maximum','tilt950','extra75','level75'])].set_index(keys) for z in (a,b)]
pd.testing.assert_frame_equal(x,y)
assert ((100*a.fp<=a.n)&(100*a.near_fp<=a.near)&(100*(a.fp-a.near_fp)<=a.n-a.near)).equals(a.passed)
for _,z in a.groupby(['split','panel','j','corrupted']):
    t=z.set_index('method')
    u=t.loc[['level75','margin','trend','combined','augmented']]
    assert u.acquisitions.nunique()==1 and not u.loss.any()
    for k in ['gain','tp','fp']:
        assert u[k].max()==u.loc['augmented',k]>=u.loc['combined',k]>=u.loc[['margin','trend'],k].max()
c=pd.read_csv(r/'exp163_sensitivity.csv').query("partitions==20")
v=a[a.split=='holdout'].groupby('method').sum(numeric_only=True)
for t in c.itertuples():
    d=v.loc[t.rule]-v.loc['level75']
    assert (d.gain,d.tp,d.fp)==(t.gained,t.true_added,t.false_added)
assert v.loc['augmented','first']-v.loc['augmented','first_lost']==467
p=pd.read_csv(r/'exp164_summary.csv').query("split!='holdout'")
print(p.groupby('method').passed.sum())
for col in ['first_lost','tp','fp']:
    q=p.pivot(index='split',columns='method',values=col)
    print(col,'add vs frozen',(q.augmented-q.combined).tolist(),'frozen vs trend',(q.combined-q.trend).tolist())
