"""Pilot planning only. No candidate was accepted as independent."""
from exp98 import np,pd,r,load_cmapss,fit,features,test_features,rule,boot,threadpool_limits
from scipy.stats import norm

def plan(complete,models):
    name='complete' if complete else 'truncated'
    pilot=pd.read_csv(r/'exp98_tests.csv').query("cohort==@name and metric=='pooled' and control=='stack'").iloc[0]
    if complete:
        ds=load_cmapss('FD004')
        u=np.unique(ds.unit,return_inverse=True)[1].ravel()
        y=np.asarray(ds.y,int)
    else:
        with np.load(r/'predictions/exp97_fd004.npz') as z:
            t,u=z['t'],z['ids']-1
            vals={k:z[k] for k in 'pchsg'}
        final=np.loadtxt(r.parent/'data/exp64_external/RUL_FD004.txt')
        y=(final[u]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30).astype(int)
    n=len(np.unique(u))
    w=np.vstack([np.ones(n,np.int32),1-np.eye(n,dtype=np.int32)])
    diffs=[]
    for i in range(3 if complete else 20):
        if complete:
            x,controls=features('fd004',ds,u,i)
            p=controls[0]
        else:
            x,p=test_features(vals,i,u,t)
        model=models[i if complete else 0][1]
        full=rule(x[:,0],x[:,5],model.decision_function(x),True)
        diffs.append(boot(full,y,u,w)-boot(p,y,u,w))
    drop=np.mean(diffs,axis=0)
    np.testing.assert_allclose([drop.min(),drop.max()],[pilot.drop_min,pilot.drop_max],atol=1e-12,rtol=0)
    se=np.sqrt((n-1)/n*np.sum((drop-drop.mean())**2))
    rows=[]
    for factor in [.5,1.,2.]:
        effect=pilot.delta*factor
        count=int(np.ceil(n*(se*(norm.ppf(.9875)+norm.ppf(.9))/effect)**2))
        assert norm.cdf(effect/(se*np.sqrt(n/count))-norm.ppf(.9875))>=.9
        rows.append(dict(cohort=name,pilot_n=n,jackknife_se=se,effect_factor=factor,
                         assumed_AP_gain=effect,projected_new_engines=count))
    return rows

if __name__=='__main__':
    assert pd.read_csv(r/'exp99_screen.csv').unmatched.sum()==0
    with threadpool_limits(limits=1):
        models=[fit(i) for i in range(3)]
        d=pd.DataFrame(plan(True,models)+plan(False,models))
        print(d.to_string(index=False))
        d.to_csv(r/'exp99_planning.csv',index=False)
