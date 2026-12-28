"""Independent arithmetic and bootstrap checks for the CARE transfer."""
from exp122 import read, cluster_ap, np, pd, root
from sklearn.metrics import average_precision_score as ap

def check():
    masks=pd.read_csv(root/'results/exp122_masks.csv')
    assert len(masks)==6
    assert sum(len(read(f)) for f in 'ABC')==95
    assert sum(sum(t[1] for t in read(f)) for f in 'ABC')==44
    assert sum(len(set(t[0] for t in read(f))) for f in 'ABC')==36
    for family in ['summary','diagnostic']:
        table=pd.read_csv(root/f'results/exp122_{family}.csv')
        assert len(table)==4 and not table.duplicated(['farm','control']).any()
        for row in table.itertuples():
            g=masks[masks.farm==row.farm]
            assert g.seed.tolist()==[122000,122001,122002]
            assert row.lower<=row.upper and 0<=row.omitted<20000
            assert (g['flags']<=g.visits).all()
            np.testing.assert_allclose([row.routed,row.reference,row.gain],
                [g.routed.mean(),g[row.control].mean(),(g.routed-g[row.control]).mean()],atol=1e-12,rtol=0)
    extra=pd.read_csv(root/'results/exp122_unshifted.csv')
    for row in extra.itertuples():
        g=masks[masks.farm==row.farm]
        np.testing.assert_allclose(row.gain,(g.unshifted-g.sequential).mean(),atol=1e-12)
        assert row.lower<=row.upper
    y=np.array([1,0,0,1,0])
    s=np.array([.4,.6,.4,.2,.1])
    w=np.array([[1,1,1,1,1],[2,2,0,1,0],[1,1,0,0,2]])
    np.testing.assert_allclose(cluster_ap(y,s,w),[ap(y,s,sample_weight=a) for a in w])
    print('Verified 95 records, 36 farm-specific turbines, all 10 contrasts and tied-score AP.')

if __name__=='__main__':
    check()
