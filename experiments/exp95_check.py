"""Reconstruct labels from raw files and verify exported FD004 comparisons."""
from exp91 import np,pd,r,ap

folder=r.parent/'data/exp64_external'
raw=pd.read_csv(folder/'test_FD004.txt',sep=r'\s+',header=None,usecols=[0,1])
end=np.loadtxt(folder/'RUL_FD004.txt')
last=raw.groupby(0)[1].transform('max')
terminal=raw[1]==last
y=(last-raw[1]+end[raw[0].to_numpy()-1]<=30).to_numpy()
report=pd.read_csv(r/'exp95_fd004.csv').set_index('method')
with np.load(r/'predictions/exp95_fd004.npz') as z:
    np.testing.assert_array_equal(z['ids'],raw[0])
    np.testing.assert_array_equal(z['t'],raw[1])
    assert abs(ap(y,z['p'])-report.loc['stack','AP'])<1e-12
    assert abs(ap(y[terminal],z['p'][terminal])-report.loc['stack','terminal_AP'])<1e-12
assert (report.engines==terminal.sum()).all()
assert (report.cycles==len(raw)).all()
assert (report.positive_engines==y[terminal].sum()).all()
assert (report.positive_cycles==y.sum()).all()
np.testing.assert_allclose(report.full_minus_method,report.loc['full','AP']-report.AP,atol=1e-12)
assert (report.lower<=report.upper).all()
print('Verified test alignment, label counts, baseline AP and paired differences.')
