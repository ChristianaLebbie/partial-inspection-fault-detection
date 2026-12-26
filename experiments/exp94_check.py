"""Check correction bounds, controls and exported paired contrasts."""
from exp94 import rule,np,pd,r

c=np.array([-2.,0.,3.])
a=np.array([1.,0.,-1.])
for p in [c,c+1e6,c-1e6]:
    np.testing.assert_array_equal(rule(c,a,p,False),a)
    assert np.max(abs(rule(c,a,p,True)-np.maximum(a,c)))<=.5
np.testing.assert_array_equal(rule(c,a,c,True),np.maximum(a,c))
d=pd.read_csv(r/'exp94_seeds.csv')
t=pd.read_csv(r/'exp94_tests.csv')
assert len(d)==15 and not d.duplicated(['dataset','seed']).any()
assert len(t)==21 and not t.duplicated(['dataset','method','control']).any()
assert (t.lower<=t.upper).all()
for z in t.itertuples():
    q=d[d.dataset==z.dataset]
    assert len(q)==3
    assert abs((q[z.method]-q[z.control]).mean()-z.delta)<1e-12
old=pd.read_csv(r/'exp93_seeds.csv')
merged=d.merge(old,on=['dataset','seed'],validate='one_to_one',suffixes=('','_old'))
assert len(merged)==15
np.testing.assert_allclose(merged.exp93,merged.full_old)
np.testing.assert_allclose(merged['stack'],merged.stack_old)
s=merged[merged.dataset=='scania']
np.testing.assert_allclose(s.full,s.plain)
print(d.groupby('dataset').mean().round(7))
print((d.full>d['stack']).groupby(d.dataset).sum())
