"""Verify history boundaries, causality, comparator replay and summary contrasts."""
from exp105 import np,pd,r,design,revise,names

class Extreme:
    def decision_function(self,x):
        return x[:,0]+100

def main():
    t=np.tile(np.arange(1,111),2)
    u=np.repeat([0,1],110)
    p=np.linspace(.05,.95,len(t))
    idx,x=design(p,t,u)
    assert len(idx)==60
    for j,i in enumerate(idx):
        for col,lag in enumerate((1,10,20,30,50,70),2):
            vals=p[i-lag-9:i-lag+1]
            assert abs(x[j,col]-np.mean(np.log(vals/(1-vals))))<1e-12
    before,x0=design(p[:198],t[:198],u[:198])
    np.testing.assert_array_equal(idx[:len(before)],before)
    np.testing.assert_array_equal(x[:len(before)],x0)
    flag=t==90
    score=revise(Extreme(),p,t,u,np.zeros(len(t)),flag)
    np.testing.assert_array_equal(score,((t>=81)&~flag).astype(float))
    d=pd.read_csv(r/'exp105_schedules.csv')
    tests=pd.read_csv(r/'exp105_tests.csv')
    prev=pd.read_csv(r/'exp104_conditional_schedules.csv')
    assert len(d)==100 and len(tests)==15 and set(d.cohort)==set(names)
    assert not tests.duplicated(['cohort','control']).any()
    for name in names:
        g=d[d.cohort==name].sort_values('schedule')
        baseline=prev[prev.cohort==name].sort_values('schedule')
        assert list(g.schedule)==list(range(104000,104020))
        np.testing.assert_allclose(g[['stack','exp103','exp104']],baseline[['stack','previous','full']],rtol=0,atol=1e-10)
        for key in ('stack','exp103','exp104'):
            test=tests[(tests.cohort==name)&(tests.control==key)].iloc[0]
            diff=g.full-g[key]
            assert abs(test.delta-diff.mean())<1e-12 and test.wins==(diff>0).sum()
            assert test.lower<=test.upper
    print('Passed lag, history, fallback, 300 comparator scores and 15 paired comparisons.')

if __name__=='__main__':
    main()
