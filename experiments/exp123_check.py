"""Independent summary, split and temporal-integrity checks for Experiment 123."""
from exp123 import np,pd,root,cache,train,bearing,scores,threadpool_limits
from hashlib import sha256
from itertools import product

def check():
    hashes=set()
    for g,b,i in product((1,2,3),range(1,6),range(25)):
        v=np.load(cache/f'{g}_{b}_{i}.npy',allow_pickle=False)
        assert v.shape==(32768,2) and np.isfinite(v).all()
        hashes.add(sha256(v.tobytes()).digest())
    assert len(hashes)==375
    fit=train(np.vstack([bearing(1,b) for b in range(1,6)]))
    a=bearing(2,1)
    old=scores(fit,a)
    a[:,2]=1-a[:,2]
    a[1:,4:]+=1
    for key,s in scores(fit,a).items():
        assert old[key][0]==s[0]
    df=pd.read_csv(root/'results/exp123_masks.csv')
    tab=pd.read_csv(root/'results/exp123_summary.csv')
    assert len(tab)==12 and len(df)==50
    assert not df.duplicated(['condition','bearing','mask']).any()
    assert set(df.condition)=={2,3} and set(df['mask'])==set(range(123000,123005))
    assert df.iloc[:,3:].apply(lambda v:v.between(0,1).all()).all()
    for row in tab.itertuples():
        part=df[df.condition==row.condition]
        assert part.groupby('bearing').size().tolist()==[5]*5
        v=part.groupby('bearing').mean()
        diffs=v.reliability-v[row.control]
        assert row.wins==(diffs>1e-12).sum()
        np.testing.assert_allclose([v.reliability.mean(),v[row.control].mean(),diffs.mean()],
            [row.ap,row.reference,row.gain],atol=1e-12,rtol=0)
        # A sign pattern meets the observed sum iff its flipped subset sums to <= 0.
        p=sum(sum(diffs.iloc[j] for j in range(5) if mask & (1<<j))<=5e-13 for mask in range(32))/32
        assert p==row.p_one_sided
    print('375 distinct recordings, 50 mask rows, 12 paired tests verified')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
