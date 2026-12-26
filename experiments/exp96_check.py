"""Audit the PHM08 file, overlap, outcome construction and results."""
import hashlib
from exp91 import np,pd,r,ap

data=r.parent/'data'
file=data/'exp96_mirror.txt'
assert hashlib.sha256(file.read_bytes()).hexdigest()=='14792b7ec05e3b1e23e2943f4709bb326242b3c9d11dda0b8b686c7a3b7ed27f'
x=np.loadtxt(file)
assert x.shape==(45918,26) and np.isfinite(x).all()
rows=set(map(tuple,x[:,5:]))
for name in ['train','test']:
    for k in range(1,5):
        old=np.loadtxt(data/'exp64_external'/f'{name}_FD00{k}.txt')
        assert not rows.intersection(map(tuple,old[:,5:]))
        if name=='train':
            np.testing.assert_array_equal(old,np.loadtxt(data/'cmapss'/f'train_FD00{k}.txt'))
print('Verified input and zero exact sensor-row matches across eight tables.')
d=pd.read_csv(r/'exp96_phm08.csv').set_index('method')
with np.load(r/'predictions/exp96_phm08.npz') as z:
    ids=z['ids']
    np.testing.assert_array_equal(ids,x[:,0])
    np.testing.assert_array_equal(z['t'],x[:,1])
    y=(pd.Series(ids).groupby(ids).cumcount(ascending=False)<=30).to_numpy()
    assert len(np.unique(ids))==218 and y.sum()==218*31
    assert abs(ap(y,z['p'])-d.loc['stack','AP'])<1e-12
    assert (d.engines==218).all() and (d.positive_cycles==y.sum()).all()
np.testing.assert_allclose(d.full_minus_method,d.loc['full','AP']-d.AP,atol=1e-12)
assert (d.lower<=d.upper).all()
print('Verified labels, ordinary AP and all contrasts.')
