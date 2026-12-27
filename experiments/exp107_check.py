"""Independent checks for observed history, fallback ranks and reported statistics."""
from exp107 import np,pd,r,observed_means,protect,names

def mechanics():
    rng=np.random.default_rng(107)
    u=np.repeat([0,1,2],120)
    t=np.tile(np.arange(1,121),3)
    z=rng.normal(size=(len(u),4))
    z[rng.random(z.shape)<.62]=np.nan
    z[u==1,2]=np.nan
    x=observed_means(z,u)
    for i in range(len(u)):
        for j in range(4):
            values=z[:i+1,j][u[:i+1]==u[i]]
            a=values[np.isfinite(values)]
            levels=[a[-k:].mean() if len(a) else 0. for k in (4,12,24)]
            np.testing.assert_allclose(x[i,j*5:j*5+5],[*levels,levels[0]-levels[1],levels[0]-levels[2]],atol=1e-12)
    np.testing.assert_allclose(x[:191],observed_means(z[:191],u[:191]))
    class Extreme:
        def predict(self,design):
            return np.where(np.arange(len(design))%2,100.,-100.)
    flag=t%7==0
    score=rng.normal(size=len(t))
    full,plain=protect(Extreme(),np.full(len(t),.5),t,u,score,flag,x)
    np.testing.assert_array_equal(full[flag],score[flag])
    np.testing.assert_array_equal(plain[t<81],score[t<81])
    assert np.all(full[~flag]<=score[~flag]+1e-12)
    assert not np.any((full[~flag,None]>full[flag])&(score[~flag,None]<=score[flag]))
    print('Observation counts, missing values, reset, prefixes and protected ranks verified.')

def verify(stem,batch):
    d=pd.read_csv(r/f'{stem}_schedules.csv')
    tests=pd.read_csv(r/f'{stem}_tests.csv')
    assert len(d)==100 and len(tests)==10
    for name in names:
        g=d[d.cohort==name]
        assert sorted(g.schedule)==list(range(batch*1000,batch*1000+20))
        for key in ['stack','exp105']:
            row=tests[(tests.cohort==name)&(tests.control==key)].iloc[0]
            delta=g.full-g[key]
            np.testing.assert_allclose([row.control_ap,row.full_ap,row.delta],[g[key].mean(),g.full.mean(),delta.mean()],atol=1e-12)
            assert row.lower<=row.upper and int((delta>0).sum())==row.wins
    print(stem,'verified')
    print(d.groupby('cohort')[['stack','exp105','plain','full']].mean())

if __name__=='__main__':
    mechanics()
    verify('exp107',104)
    verify('exp107_replication',103)
