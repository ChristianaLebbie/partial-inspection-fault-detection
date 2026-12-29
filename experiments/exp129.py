"""Availability-triggered switching on CARE. Rebuild Exp122 features first."""
from exp122 import read,cluster_ap,cache,seeds,root,np,pd,LogisticRegression,threadpool_limits

def mix(s,b,w):
    def lp(x,y):
        return np.logaddexp(np.log1p(-w)-np.logaddexp(0,-x),np.log(w)-np.logaddexp(0,-y))
    return lp(s,b)-lp(-s,-b)

def run():
    source=read('A')
    x=np.vstack([v for _,_,a in source for v in a])
    labels=np.concatenate([np.full(len(v),y) for _,y,a in source for v in a])
    weight=np.concatenate([np.full(len(v),1/len(v)/len(seeds)) for _,_,a in source for v in a])
    models=[LogisticRegression(max_iter=1000).fit(x[:,j:j+6],labels,sample_weight=weight) for j in (0,6)]
    ref=pd.read_csv(root/'results/exp122_masks.csv').set_index(['farm','seed'])
    rows,summary=[],[]
    for farm in 'BC':
        files=sorted(cache.glob(f'exp122_{farm}_*.npz'))
        data=read(farm)
        u=np.unique([i for i,_,_ in data],return_inverse=True)[1].ravel()
        n=int(u.max()+1)
        y=np.array([k for _,k,_ in data])
        weights=np.random.default_rng(129000+ord(farm)).multinomial(n,np.full(n,1/n),20000)[:,u]
        valid=(weights@y>0)&(weights@(1-y)>0)
        w=np.vstack([np.ones(len(y),int),weights[valid]])
        scores={}
        for j,seed in enumerate(seeds):
            preds=[]
            affected=set()
            visits=lost=flags=incidents=0
            for path,(asset,label,a) in zip(files,data):
                v=a[j]
                with np.load(cache/path.name.replace('exp122','exp129')) as z:
                    assert int(z['asset'])==asset
                    hit,f=z[str(seed)].T
                assert len(f)==len(v) and np.all(~hit|f)
                if f.any():
                    affected.add(asset)
                    if farm=='C' and int(path.stem.split('_')[-1]) in (5,31,79,90):
                        incidents+=1
                visits+=len(v)
                lost+=hit.sum()
                flags+=f.sum()
                s=models[0].decision_function(v[:,:6])
                b=models[1].decision_function(v[:,6:12])
                preds.append([q.mean() for q in (np.where(f,b,s),s,mix(s,b,.5),mix(s,b,.1),b)])
            row=dict(farm=farm,seed=seed,turbines=n,events=len(y),positive=y.sum(),visits=visits,
                     missing=lost,switched=flags,affected=len(affected),incident_overlap=incidents)
            for key,p in zip(('switch','regular','equal','fixed','reduced'),np.array(preds).T):
                values=cluster_ap(y,p,w)
                scores[key]=scores.get(key,0)+values/len(seeds)
                row[key]=values[0]
            assert abs(row['regular']-ref.loc[(farm,seed),'sequential'])<1e-10
            assert visits==ref.loc[(farm,seed),'visits']
            rows.append(row)
        for k in ('regular','equal','fixed'):
            delta=scores['switch']-scores[k]
            lo,hi=np.percentile(delta[1:],[2.5/6,100-2.5/6])
            summary.append(dict(farm=farm,control=k,retained=valid.sum(),gain=delta[0],lower=lo,upper=hi))
    for tag,records in [('masks',rows),('summary',summary)]:
        d=pd.DataFrame(records)
        print(d.to_string(index=False))
        d.to_csv(root/f'results/exp129_{tag}.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
