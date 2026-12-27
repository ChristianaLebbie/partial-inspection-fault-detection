"""Cross-check the age rule, both sets of outputs, and paired AP calculations."""
from exp109 import np,pd,r,logit,safeguard,names,set_num_threads,draws_ap,ap
from exp108_check import verify_ap
from exp107_check import mechanics

def verify_rule():
    a=np.loadtxt(r.parent/'data/cmapss/train_FD002.txt',usecols=(0,1))
    age=pd.Series(a[:,1]).groupby(a[:,0]).max()-30
    assert len(age)==260
    limits=age.quantile([.90,.95]).to_numpy()
    np.testing.assert_allclose(limits,[241.1,267.1])
    p=np.full(6,.5)
    s=np.array([-4.,-4.,-4.,-4.,0.,-4.])
    t=np.array([1.,limits[0],limits.mean(),limits[1],350.,350.])
    flags=np.array([0,0,0,0,0,1],bool)
    np.testing.assert_allclose(safeguard(s,p,t,flags,limits),[-4,-4,-3,-2,0,-4])
    # Independent check of the weighted routine on actual FD001 test observations.
    with np.load(r/'predictions/exp104_104000.npz') as z:
        ix=z['panel']==3
        u=z['ids'][ix]-3001
        t=z['t'][ix]
        p=z['p'][ix]
    final=np.loadtxt(r.parent/'data/exp64_external/RUL_FD001.txt')
    end=np.r_[np.diff(u)!=0,True]
    y=(final[u]+t[end][u]-t<=30).astype(int)
    assert len(final)==100 and y[end].sum()==25
    w=np.vstack([np.ones(100,np.int32),np.random.default_rng(107303).multinomial(100,np.full(100,.01),10).astype(np.int32)])
    np.testing.assert_allclose(draws_ap(p,y,u,w),[ap(y,p,sample_weight=v[u]) for v in w[1:]],atol=1e-12)
    print('Age limits, bypass, interpolation and real-data weighted AP passed.')

def check(batch,stem="exp109"):
    suffix='' if batch==104 else '_replication'
    prefix=stem+suffix
    d=pd.read_csv(r/f'{prefix}_schedules.csv')
    ref=pd.read_csv(r/f'exp107{suffix}_schedules.csv')
    tests=pd.read_csv(r/f'{prefix}_tests.csv')
    assert len(d)==100 and len(tests)==5 and tests.cohort.nunique()==5
    for name in names:
        g=d[d.cohort==name].sort_values('schedule')
        prev=ref[ref.cohort==name].sort_values('schedule')
        assert g.schedule.tolist()==list(range(batch*1000,batch*1000+20))
        np.testing.assert_allclose(g[['stack','exp105','exp107']],prev[['stack','exp105','full']],rtol=0,atol=1e-10)
        z=tests[tests.cohort==name].iloc[0]
        diff=g.full-g['stack']
        np.testing.assert_allclose([z.stack,z.exp107,z.full,z.delta],[g['stack'].mean(),g.exp107.mean(),g.full.mean(),diff.mean()],atol=1e-12)
        assert z.resamples==50000 and z.wins==(diff>0).sum()
        assert z.lower995<=z.lower<=z.upper<=z.upper995
    om=pd.read_csv(r/f'{stem}_omissions_{batch}.csv')
    assert om.omitted_engine.tolist()==list(range(1,101)) and np.isfinite(om.delta).all()
    print(batch,'wins',tests.wins.sum(),'99%',sum(tests.lower>0),'99.5%',sum(tests.lower995>0))
    print('Omission range',om.delta.min(),om.delta.max(),'without 49',om.delta.iloc[48])

if __name__=='__main__':
    set_num_threads(2)
    mechanics()
    verify_ap()
    verify_rule()
    check(104)
    check(103)
    check(104,'exp109_robust')
    check(103,'exp109_robust')
