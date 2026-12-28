"""Verify input uniqueness, paired aggregation, counts and exact distribution."""
from exp124 import root,cache,np,pd
from hashlib import sha256
from itertools import product

def check():
    hashes=set()
    for f in cache.glob('*.npy'):
        v=np.load(f,allow_pickle=False)
        assert v.shape==(2560,2) and np.isfinite(v).all()
        hashes.add(sha256(v.tobytes()).digest())
    assert len(hashes)==425
    def load(k):
        return pd.read_csv(root/f'results/exp124_{k}.csv')
    a,b,d,r=map(load,['masks','bearings','diagnostic','summary'])
    assert len(a)==85 and len(b)==17 and len(d)==50 and len(r)==1
    assert not a.duplicated(['condition','bearing','mask']).any()
    assert a.groupby(['condition','bearing']).size().eq(5).all()
    assert b.groupby('condition').size().tolist()==[7,7,3]
    assert a.iloc[:,3:].apply(lambda s:s.between(0,1).all()).all()
    assert d[['lost','gained','ties']].sum().tolist()==[88,73,0]
    np.testing.assert_allclose(a.drop(columns='mask').groupby(['condition','bearing']).mean().reset_index(),b,atol=1e-12)
    diff=b['median']-b.equal
    row=r.iloc[0]
    assert abs(row.gain-diff.mean())<1e-12
    assert row.wins==(diff>1e-12).sum() and row.losses==(diff< -1e-12).sum()
    assert row.ties==(diff.abs()<=1e-12).sum()
    assert row.all_positive==(diff.groupby(b.condition).mean()>0).all()
    sums=[0.]
    for delta in diff:
        sums+=[v+delta for v in sums]
    assert row.p_one_sided==sum(x<=5e-13 for x in sums)/len(sums)
    controls=load('controls')
    assert len(controls)==5
    for rec in controls.itertuples():
        diff=b[rec.method]-b.equal
        np.testing.assert_allclose(diff.mean(),rec.gain,atol=1e-12)
        sums=[0.]
        for delta in diff:
            sums+=[v+delta for v in sums]
        null=diff.sum()-2*np.array(sums)
        assert np.mean(abs(null)>=abs(diff.sum())-1e-12)==rec.p_two_sided
    print('425 distinct records, AP aggregates and 131072 sign patterns verified')
if __name__=='__main__':
    check()
