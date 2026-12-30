"""Cross-check against 145, verify timing counts, denominators and causal features."""
from exp146 import np,pd,r,build
t=pd.read_csv(r/'exp146_results.csv')
c=pd.read_csv(r/'exp146_calibration.csv')
b=pd.read_csv(r/'exp145_results.csv').query("method=='keep'").set_index(['group','seed','dirty'])
assert len(t)==180 and len(c)==15 and not t.duplicated(['j','dirty','mode','model']).any()
for z in t.itertuples():
    ref=b.loc[['original','repeat','third','new','fresh'][z.j//3],131000+z.j%3,z.dirty]
    assert (ref.n,ref.fp,ref.recovered,ref.added,ref.first)==(z.n,z.original_fp,z.recovered,z.added,z.first)
    assert z.fp==z.original_fp+z.added-z.cleared and np.isclose(z.rate,z.fp/z.n)
    assert 0<=z.near_fp<=z.fp and z.near_fp<=z.near and z.near_cleared<=z.cleared
    assert z.first_lost<=z.lost and z.intact_lost<=z.lost
    assert z.tp==ref.alarms-ref.fp+z.recovered-z.lost
# Changing all later sensor values must leave the earlier feature vectors unchanged.
d=pd.DataFrame(dict(engine=np.repeat([1,2],50),cycle=np.tile(np.arange(1,51),2),c1=0.,c2=0.,c3=0.,m2=np.arange(100.)))
ref=pd.DataFrame({'m2':[0.]}),pd.DataFrame({'m2':[1.]})
before=build(d,ref,['m2'])
d.loc[30:49,'m2']=1000.
after=build(d,ref,['m2'])
np.testing.assert_allclose(before[d.index.isin(range(30))],after[:30],equal_nan=True)
np.testing.assert_allclose(before[50:],after[50:],equal_nan=True)
print('Passed baseline, count, rate, timing and feature checks')
t['pass']=t.rate<=.01
t['net']=t.recovered+t.cleared-t.lost-t.added
print(t.groupby(['model','mode']).agg({'pass':'sum','rate':'max','lost':'sum','first_lost':'sum','intact_lost':'sum','cleared':'sum','near_cleared':'sum','net':'sum'}).to_string())
print(t.groupby(['model','mode','dirty'])[['lost','cleared','near','near_fp']].sum().to_string())
