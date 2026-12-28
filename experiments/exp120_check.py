"""Verify Experiment 120 aggregates, plus the cluster bootstrap with ties."""
from exp108 import draws_ap, np, pd, ap, r
from sklearn.metrics import average_precision_score

def check():
    a=pd.read_csv(r/'exp120_masks.csv')
    b=pd.read_csv(r/'exp120_summary.csv').set_index('control')
    assert a.seed.tolist()==list(range(120000,120005))
    assert a.engines.eq(259).all() and a.positive_engines.eq(61).all()
    assert set(b.index)=={'stack','base','zero','age','sequential'} and len(b)==5
    assert np.isfinite(a.values).all() and np.isfinite(b.values).all()
    for k,row in b.iterrows():
        np.testing.assert_allclose([row.reference,row.fixed,row.gain],
            [a[k].mean(),a.fixed.mean(),(a.fixed-a[k]).mean()],atol=1e-12)
        assert row.low<=row.high and row.undefined==0
        assert a[k].between(0,1).all() and a.fixed.between(0,1).all()
    y=np.array([0,1,0,1,0,1])
    s=np.array([.9,.9,.8,.6,.5,.4])
    u=np.repeat(np.arange(3),2)
    w=np.array([[1,1,1],[2,0,1],[0,1,2],[1,2,0]])
    np.testing.assert_allclose(draws_ap(s,y,u,w),
        [average_precision_score(y,s,sample_weight=v[u]) for v in w[1:]])
    print('Experiment 120 checks passed')

if __name__=='__main__':
    check()
