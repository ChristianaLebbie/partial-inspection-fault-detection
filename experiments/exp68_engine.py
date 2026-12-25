"""Replay the pair detector and retain the archived learned branch."""
from exp64_acquire import *
from pfi.data import CMAPSS_GROUPS as groups,CMAPSS_SENSORS
from types import SimpleNamespace
from exp68_policy import choose,history_arrays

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

    pairs=[]
    for g in groups:
        single=x.copy()
        single.loc[:,~x.columns.isin(groups[g])]=np.nan
        pair=x.copy()
        pair.loc[:,groups[g]]=np.nan

        pairs.append(pd.concat([pair,settings],axis=1))
    def fit(views,a,b):
        p,_=fit_predict(pd.concat([v.iloc[a] for v in views]),np.tile(y[a],3),
                        pd.concat([v.iloc[b] for v in views]),seed,params)
        return p.reshape(3,-1).T
    two=fit(pairs,tr,target)
    del pairs,train,test,raw
    base=root/'results'/'predictions'
    for schedule,fn in [('random',random_mix),('rotating',round_robin)]:
        sch=fn(d,seed+100)
        initial=np.array([list(groups).index(g) for g in sch])
        shown=apply_schedule(x,sch,groups)
        prior,use=choose(shown,groups,history_arrays(shown,u,order),tr,target,initial)
        p=two[np.arange(len(target)),3-initial[target]-prior]
        cutoff=np.quantile(p[:len(cal)][y[cal]==0],.9975,method='higher')
        with np.load(base/f'exp64_{fd}_{schedule}.npz') as z:
            assert np.array_equal(z['unit'],u[te]) and np.array_equal(z['y'],y[te])
            assert np.array_equal(z['first'],initial[te])
            score=z['scores']
            cut=z['cut']
            learned=z['actions'][:,3]
            replay=two[len(cal):][np.arange(len(te)),3-initial[te]-learned]
            np.testing.assert_allclose(replay,score[:,4],atol=1e-7,rtol=0)
        prob=np.c_[score[:,0],score[:,4],p[len(cal):]]
        np.savez_compressed(base/f'exp68_{fd}_{schedule}.npz',scores=prob,cuts=np.r_[cut[0],cut[4],cutoff,cut[5]],
            y=y[te],unit=u[te],first=initial[te],actions=np.c_[learned,prior[len(cal):]],use=use[len(cal):])
        print(fd,schedule,'verified and saved',flush=True)

if __name__=='__main__':run(sys.argv[1])
