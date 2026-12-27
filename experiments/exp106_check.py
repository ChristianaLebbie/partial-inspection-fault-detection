"""Verify causal feature windows and aggregate comparisons."""
from exp106 import np,pd,r,trends,correction,blend,names

class Constant:
    def predict(self,x):
        return np.full(len(x),100.)

def check(stem):
    t=np.tile(np.arange(1,121),2)
    u=np.repeat([0,1],120)
    m=t%2
    observed=pd.DataFrame({'a':np.where(t%3==0,np.nan,t+u*120),'b':np.where(t>50,t,np.nan)})
    mu=pd.DataFrame({'a':[1,3],'b':[2,5]})
    sd=mu+1
    z=trends(observed,m,u,mu,sd)
    v=(observed.values-mu.values[m])/sd.values[m]
    for i in range(len(t)):
        parts=[]
        for k in (12,36,72):
            segment=v[i-min(t[i],k)+1:i+1]
            parts.append(np.nansum(segment,axis=0)/np.maximum(1,np.isfinite(segment).sum(0)))
        np.testing.assert_allclose(z[i],np.hstack(parts+[parts[0]-parts[1],parts[0]-parts[2]]),atol=1e-10)
    np.testing.assert_allclose(z[:214],trends(observed.iloc[:214],m[:214],u[:214],mu,sd))
    flag=t%5==0
    out=correction(Constant(),np.full(len(t),.5),t,u,np.zeros(len(t)),flag,z)
    np.testing.assert_array_equal(out,((t>=81)&~flag).astype(float))
    prior=(t==90)&(u==0)
    out=blend(Constant(),np.full(len(t),.5),t,u,np.zeros(len(t)),prior,z)
    np.testing.assert_array_equal(out,2*((t>=81)&~((t>=90)&(u==0))).astype(float))
    d=pd.read_csv(r/f'{stem}_schedules.csv')
    prev=pd.read_csv(r/'exp105_schedules.csv')
    tests=pd.read_csv(r/f'{stem}_tests.csv')
    assert len(d)==100 and len(tests)==10
    for name in names:
        g=d[d.cohort==name].sort_values('schedule')
        old=prev[prev.cohort==name].sort_values('schedule')
        assert list(g.schedule)==list(range(104000,104020))
        np.testing.assert_allclose(g[['stack','exp105']],old[['stack','full']],atol=1e-10,rtol=0)
        for ref in ('stack','exp105'):
            test=tests[(tests.cohort==name)&(tests.control==ref)].iloc[0]
            diff=g.full-g[ref]
            np.testing.assert_allclose([test.delta,test.control_ap,test.full_ap],[diff.mean(),g[ref].mean(),g.full.mean()],atol=1e-12)
            assert test.wins==(diff>0).sum() and test.lower<=test.upper
    print('Causal windows, early and fallback bypass, 200 references and 10 comparisons verified.')

if __name__=='__main__':
    check('exp106')
    check('exp106_blend')
