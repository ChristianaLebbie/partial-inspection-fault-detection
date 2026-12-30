"""Check paired counts, reference reproduction and alarm denominators."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp160_cells.csv')
b=pd.read_csv(r/'exp159_cells.csv')
keys=['split','method','panel','j','corrupted']
assert len(a)==11*12*120 and not a.duplicated(keys).any()
a,b=a.set_index(keys),b.set_index(keys)
ix=b.index.intersection(a.index)
assert len(ix)==11*2*120
pd.testing.assert_frame_equal(a.loc[ix,b.columns],b.loc[ix])
a=a.reset_index()
ok=(100*a.fp<=a.n)&(100*a.near_fp<=a.near)&(100*(a.fp-a.near_fp)<=a.n-a.near)
assert (ok==a.passed).all()
assert (a.rescued<=a.max_only).all()
assert not a.loc[a.method!='maximum','forfeited'].any()
loss=a.first_lost.groupby([a.split,a.panel,a.j,a.corrupted]).transform('max')
g=a.groupby(['split','panel','j','corrupted'])
base=g.first_lost.transform(lambda x:x[a.loc[x.index,'method']=='ordered'].iloc[0])
k=a.method.str.startswith('tilt')|(a.method=='rescue')
assert (base[k]-a.first_lost[k]==a.rescued[k]).all()
print(a[a.split=='holdout'].groupby('method')[['rescued','forfeited','first_lost','fp']].sum())
d=a[(a.split!='holdout')&(a.method=='tilt950')].groupby('split')
print(d[['fp','passed']].sum(),d.near_rate.max().max())

print(a[a.split!='holdout'].groupby('method').passed.sum())
