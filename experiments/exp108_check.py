"""Cross-check compressed AP computation, saved references and intervals."""
from exp108 import np,pd,r,draws_ap,ap,names,set_num_threads,protect
from exp107_check import mechanics

def verify_ap():
    # Include ties, a tied last positive, zero weights and a negative-only suffix.
    p=np.array([.8,.8,.6,.3,.3,.2,.1])
    y=np.array([0,1,0,1,0,0,0])
    u=np.array([0,0,1,2,1,2,1])
    w=np.array([[1,1,1],[2,0,1],[0,1,2],[1,2,0],[0,3,0]],np.int32)
    actual=draws_ap(p,y,u,w)
    np.testing.assert_allclose(actual[:-1],[ap(y,p,sample_weight=v[u]) for v in w[1:-1]])
    assert np.isnan(actual[-1])
    class Extreme:
        def predict(self,x):
            return np.where(np.arange(len(x))%2,10.,-10.)
    unit=np.repeat([0,1],120)
    t=np.tile(np.arange(1,121),2)
    flag=t%4==0
    prev=np.zeros(len(t))
    full,plain=protect(Extreme(),np.full(len(t),.5),t,unit,prev,flag,np.zeros((len(t),1)))
    assert np.all(full<=prev) and np.array_equal(full[flag],prev[flag])
    assert np.max(abs(plain-prev))==2
    print('Weighted AP and rank-protection checks passed.')

def check(batch,aligned=False):
    prefix='exp108' if batch==104 else 'exp108_replication'
    reference=prefix.replace('108','107')
    if aligned:
        prefix=prefix.replace('108','108_aligned')
    d=pd.read_csv(r/f'{prefix}_schedules.csv')
    ref=pd.read_csv(r/f"{reference}_schedules.csv")
    tests=pd.read_csv(r/f'{prefix}_tests.csv')
    assert len(tests)==5 and len(d)==100
    for name in names:
        g=d[d.cohort==name].sort_values('schedule')
        prev=ref[ref.cohort==name].sort_values('schedule')
        assert g.schedule.tolist()==list(range(batch*1000,batch*1000+20))
        np.testing.assert_allclose(g[['stack','exp105','exp107']],prev[['stack','exp105','full']],rtol=0,atol=1e-10)
        z=tests[tests.cohort==name].iloc[0]
        diff=g.full-g['stack']
        np.testing.assert_allclose([z.stack,z.exp107,z.full,z.delta],[g['stack'].mean(),g.exp107.mean(),g.full.mean(),diff.mean()],rtol=0,atol=1e-12)
        assert z.resamples==50000 and z.wins==(diff>0).sum()
        assert z.lower995<=z.lower<=z.upper<=z.upper995
    print(batch,'verified',tests.wins.sum(),'wins;',sum(tests.lower>0),'positive 99% bounds')

if __name__=='__main__':
    set_num_threads(2)
    mechanics()
    verify_ap()
    check(104)
    check(103)
    from exp108_aligned import aligned
    u=np.repeat([0,1],15)
    t=np.tile(np.arange(81,96),2)
    flag=(t==86)|(t==90)
    pred=np.random.default_rng(108).normal(size=len(t))
    out=aligned(pred,u,t,flag)
    for i in range(len(t)):
        actual=[pred[i]]
        for lag in range(1,5):
            if i<lag or u[i]!=u[i-lag] or flag[i] or flag[i-lag]:
                break
            actual.append(pred[i-lag]+lag/4)
        assert abs(out[i]-np.mean(actual))<1e-12
    print('Time alignment and reset checks passed.')
    check(104,True)
    check(103,True)
