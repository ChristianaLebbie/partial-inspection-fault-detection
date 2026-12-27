"""Verify calibration, baselines, engine boundaries and summary statistics."""
from exp104 import np,pd,r,ap,names,age_parameters,load_cmapss,adjust,logit

def check(stem):
    ds=load_cmapss('FD002')
    slope,center=age_parameters(ds)
    ix=pd.Series(ds.unit).groupby(ds.unit).cumcount(ascending=False).values==30
    x=np.log(ds.order[ix])
    with np.load(r/'predictions/exp57_fd002_STACK_CHS_s0.npz') as z:
        v=logit(np.clip(z['p'][ix].astype(float),1e-6,1-1e-6))
    np.testing.assert_allclose(slope,np.cov(x,v)[0,1]/np.var(x,ddof=1))
    np.testing.assert_allclose(center,x.mean())
    assert abs(np.cov(x,adjust(v,ds.order[ix],np.zeros(len(v),bool),slope,center))[0,1])<1e-10
    out=adjust(np.zeros(4),np.array([1,60,300,300]),np.array([0,0,0,1]),slope,center)
    assert out[0]==out[1] and out[0]>0>out[2] and out[3]==0
    d=pd.read_csv(r/f'{stem}_schedules.csv')
    z=pd.read_csv(r/f'{stem}_tests.csv')
    assert len(d)==100 and len(z)==10
    assert not z.duplicated(['cohort','control']).any()
    assert set(z.control)=={'stack','previous'} and set(z.cohort)==set(names)
    for row in z.itertuples():
        g=d[d.cohort==row.cohort]
        assert sorted(g.schedule)==list(range(104000,104020))
        diff=g.full-g[row.control]
        np.testing.assert_allclose([row.control_ap,row.full_ap,row.delta],
                                   [g[row.control].mean(),g.full.mean(),diff.mean()],atol=1e-12)
        assert int((diff>0).sum())==row.wins and row.lower<=row.upper
    for seed in range(104000,104020):
        with np.load(r/f'predictions/exp104_{seed}.npz') as q:
            panel,ids,p,t=[q[k] for k in ('panel','ids','p','t')]
        for i,name in enumerate(names):
            mask=panel==i
            u=ids[mask]-1000*i-1
            end=np.r_[np.diff(u)!=0,True]
            final=np.zeros(end.sum()) if i<3 else np.loadtxt(r.parent/f'data/exp64_external/RUL_{name[:5].upper()}.txt')
            y=(final[u]+t[mask][end][u]-t[mask]<=30)
            g=d[(d.cohort==name)&(d.schedule==seed)]
            assert abs(ap(y,p[mask])-g['stack'].iloc[0])<1e-12
    print('Source slope, fallback protection, 100 baseline APs and 10 comparisons verified.')

if __name__=='__main__':
    check('exp104')
    check('exp104_conditional')
    cols=['cohort','schedule','stack','previous','switched']
    pd.testing.assert_frame_equal(pd.read_csv(r/'exp104_schedules.csv')[cols],
                                  pd.read_csv(r/'exp104_conditional_schedules.csv')[cols])
