"""Separate engine trajectories. Proxy routing labels are training-only."""
from exp64_acquire import *
from pfi.data import CMAPSS_GROUPS as groups,CMAPSS_SENSORS
from types import SimpleNamespace
from sklearn.model_selection import GroupKFold

def run(fd):
    data=root/'data'/'exp64_external'
    train=np.loadtxt(data/f'train_{fd}.txt')
    assert np.array_equal(train,np.loadtxt(root/'data'/'cmapss'/f'train_{fd}.txt'))
    test=np.loadtxt(data/f'test_{fd}.txt')
    end=np.loadtxt(data/f'RUL_{fd}.txt')
    assert len(end)==len(np.unique(test[:,0]))==dict(FD001=100,FD002=259,FD003=100,FD004=248)[fd]
    assert not set(map(tuple,train[train[:,1]==1,2:]))&set(map(tuple,test[test[:,1]==1,2:]))
    raw=np.vstack([train,test])
    is_test=np.arange(len(raw))>=len(train)
    u=raw[:,0].astype(int)+1000*is_test
    order=raw[:,1].astype(int)
    last=np.zeros(u.max()+1,int)
    np.maximum.at(last,u,order)
    assert np.array_equal(np.bincount(u),last)
    remain=last[u]-order
    remain[is_test]+=end[test[:,0].astype(int)-1].astype(int)
    y=(remain<=30).astype(int)
    d=SimpleNamespace(y=y,unit=u,order=order,groups=groups)
    x=pd.DataFrame(raw[:,5:],columns=['m'+str(i) for i in range(1,22)])[CMAPSS_SENSORS]
    settings=pd.DataFrame(raw[:,2:5],columns=['s1','s2','s3'])
    tr=np.where(~is_test&(u%5!=0))[0]
    cal=np.where(~is_test&(u%5==0))[0]
    te=np.where(is_test)[0]
    assert len(set(u[tr])|set(u[cal])|set(u[te]))==sum(len(set(u[r])) for r in [tr,cal,te])
    target=np.r_[cal,te]
    seed=6410
    params=dict(XGB,n_jobs=1,n_estimators=120)
    singles=[]
    pairs=[]
    for g in groups:
        single=x.copy()
        single.loc[:,~x.columns.isin(groups[g])]=np.nan
        pair=x.copy()
        pair.loc[:,groups[g]]=np.nan
        singles.append(pd.concat([single,settings],axis=1))
        pairs.append(pd.concat([pair,settings],axis=1))
    def fit(views,a,b):
        p,_=fit_predict(pd.concat([v.iloc[a] for v in views]),np.tile(y[a],3),
                        pd.concat([v.iloc[b] for v in views]),seed,params)
        return p.reshape(3,-1).T
    truth=np.full(len(y),3)
    for a,b in GroupKFold(3).split(tr,groups=u[tr]):
        idx=tr[b][y[tr[b]]==1]
        truth[idx]=fit(singles,tr[a],idx).argmax(1)
    assert set(truth[tr])==set(range(4))
    one=fit(singles,tr,target)
    two=fit(pairs,tr,target)
    print(fd,'shared models fitted',flush=True)
    for schedule,fn in [('random',random_mix),('rotating',round_robin)]:
        rng=np.random.default_rng(seed)
        sch=fn(d,seed+100)
        initial=np.array([list(groups).index(g) for g in sch])
        shown=apply_schedule(x,sch,groups)
        policy=pd.concat([shown,settings,past_features(shown,u,order)],axis=1)
        route=XGBClassifier(**dict(params,max_depth=3,eval_metric='mlogloss'),random_state=seed)
        route.fit(policy.iloc[tr],truth[tr])
        fixed=[]
        for g in range(3):
            count=np.bincount(truth[tr[initial[tr]==g]],minlength=4)[:3]
            count[g]=-1
            fixed.append(count.argmax())
        def choose(idx):
            start=initial[idx]
            z=route.predict_proba(policy.iloc[idx])[:,:3].copy()
            z[np.arange(len(idx)),start]=-1
            adaptive=z.argmax(1)
            matched=adaptive.copy()
            for g in range(3):
                matched[start==g]=rng.permutation(adaptive[start==g])
            return np.c_[np.array(fixed)[start],(start+rng.integers(1,3,len(idx)))%3,matched,adaptive]
        a=np.vstack([choose(cal),choose(te)])
        first=initial[target]
        assert (a!=first[:,None]).all()
        r=np.arange(len(target))
        p=np.c_[one[r,first],two[r[:,None],3-first[:,None]-a]]
        normal=p[:len(cal)][y[cal]==0]
        cut=np.r_[np.quantile(normal[:,0],.993,method='higher'),
                  np.quantile(normal[:,1:],.9975,axis=0,method='higher'),
                  np.quantile(normal[:,0],.996,method='higher')]
        dest=root/'results'/'predictions'/f'exp64_{fd}_{schedule}.npz'
        np.savez_compressed(dest,y=y[te],unit=u[te],scores=p[len(cal):],actions=a[len(cal):],
                            first=initial[te],cut=cut,normal=normal)
        print(fd,schedule,'saved',flush=True)
if __name__=='__main__':run(sys.argv[1])
