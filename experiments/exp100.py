"""Run primary analysis, then use --transfer for frozen test predictions."""
import sys
from exp98 import (np,pd,r,load_cmapss,features,make_pipeline,StandardScaler,
                   LogisticRegression,threadpool_limits,ap,boot,rule,test_features)

panels=['fd001','fd002','fd003']

def main(transfer):
    cache={}
    for name in panels:
        ds=load_cmapss(name.upper())
        u=np.unique(ds.unit,return_inverse=True)[1].ravel()
        sets=[]
        for seed in range(1 if transfer else 3):
            x,ctrl=features(name,ds,u,seed)
            sets.append((x,ctrl[0]))
        cache[name]=(np.asarray(ds.y,int),u,sets)
    if transfer:
        with np.load(r/'predictions/exp100_transfer.npz') as z:
            data=dict(z)
    rows=[]
    tests=[]
    names=panels+['phm08'] if transfer else panels
    family='transfer' if transfer else 'primary'
    for k,name in enumerate(names):
        source=[j for j in panels if j!=('fd002' if transfer else name)]
        if transfer:
            ix=data['panel']==k
            t=data['t'][ix]
            ids,u=np.unique(data['ids'][ix],return_inverse=True)
            u=u.ravel()
            assert np.array_equal(ids-k*1000,np.arange(len(ids))+1)
            assert (np.diff(t)[np.diff(u)==0]==1).all()
            last=np.r_[np.diff(u)!=0,True]
            final=np.zeros(len(ids)) if k==3 else np.loadtxt(r.parent/f'data/exp64_external/RUL_{name.upper()}.txt')
            y=(final[u]+t[last][u]-t<=30).astype(int)
            sets=[test_features({q:data[q][ix][None,:] for q in 'pchsg'},0,u,t)]
        else:
            y,u,sets=cache[name]
        n=int(u.max())+1
        rng=np.random.default_rng(100000+k+3*int(transfer))
        w=np.vstack([np.ones(n,np.int32),rng.multinomial(n,np.full(n,1/n),10000).astype(np.int32)])
        draws=[]
        for seed,(x,p) in enumerate(sets):
            train=np.vstack([cache[j][2][seed][0] for j in source])
            labels=np.concatenate([cache[j][0] for j in source])
            scores=dict(stack=p,anchor=np.maximum(x[:,0],x[:,5]))
            for key,width in [('generic',7),('full',15)]:
                model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
                pred=model.fit(train[:,:width],labels).decision_function(x[:,:width])
                scores[key]=rule(x[:,0],x[:,5],pred,True)
            assert np.max(abs(scores['full']-scores['anchor']))<=.500000001
            metrics={key:ap(y,v) for key,v in scores.items()}
            rows.append(dict(panel=name,seed=seed,engines=n,positive_engines=len(np.unique(u[y==1])),
                             cycles=len(y),positive_cycles=y.sum(),**metrics))
            draws.append([boot(scores[j],y,u,w) for j in ['stack','generic','full']])
        m=np.mean(draws,axis=0)
        assert np.isfinite(m).all()
        d=pd.DataFrame(rows[-len(sets):]).mean(numeric_only=True)
        for j,key in enumerate(['stack','generic']):
            tail=.025/len(names)
            lo,hi=np.quantile(m[2]-m[j],[tail,1-tail])
            tests.append(dict(panel=name,control=key,full_ap=d.full,control_ap=d[key],
                              delta=d.full-d[key],lower=lo,upper=hi))
        print(name,d.to_dict(),tests[-2]['lower'],flush=True)
    pd.DataFrame(rows).to_csv(r/f'exp100_{family}_scores.csv',index=False)
    pd.DataFrame(tests).to_csv(r/f'exp100_{family}_tests.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main('--transfer' in sys.argv)
