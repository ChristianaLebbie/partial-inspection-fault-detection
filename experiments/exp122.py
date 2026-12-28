"""Experiment 122. Event AP with paired turbine resampling."""
from exp122_prepare import np,pd,cache,seeds,root
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

def read(farm):
    data=[]
    for p in sorted(cache.glob(f'exp122_{farm}_*.npz')):
        with np.load(p) as z:
            data.append((int(z['asset']),int(z['label']),[z[str(s)] for s in seeds]))
    return data

def cluster_ap(y,s,w):
    order=np.argsort(-s)
    ends=np.flatnonzero(np.r_[np.diff(s[order])!=0,True])
    pos=(w[:,order]*y[order]).cumsum(1)[:,ends]
    total=w[:,order].cumsum(1)[:,ends]
    recall=np.diff(pos,axis=1,prepend=0)/pos[:,[-1]]
    ap=(recall*pos/np.maximum(total,1)).sum(1)
    for j in range(min(5,len(w))):
        np.testing.assert_allclose(ap[j],average_precision_score(y,s,sample_weight=w[j]))
    return ap

def run():
    source=read('A')
    x=np.vstack([v for _,_,a in source for v in a])
    labels=np.concatenate([np.full(len(v),y) for _,y,a in source for v in a])
    weight=np.concatenate([np.full(len(v),1/len(v)/len(seeds)) for _,_,a in source for v in a])
    models=[LogisticRegression(max_iter=1000).fit(x[:,j:j+6],labels,sample_weight=weight) for j in (0,6)]
    rows=[]
    diagnostic=[]
    exploratory=[]
    summary=[]
    for farm in 'BC':
        data=read(farm)
        u=np.unique([i for i,_,_ in data],return_inverse=True)[1].ravel()
        n=int(u.max()+1)
        y=np.array([k for _,k,_ in data])
        rng=np.random.default_rng(122000+ord(farm))
        weights=rng.multinomial(n,np.full(n,1/n),20000)[:,u]
        valid=(weights@y>0)&(weights@(1-y)>0)
        w=np.vstack([np.ones(len(y),int),weights[valid]])
        scores={}
        for j,seed in enumerate(seeds):
            visits=flags=0
            predictions=[]
            for _,_,a in data:
                v=a[j]
                regular=models[0].decision_function(v[:,:6])
                reduced=models[1].decision_function(v[:,6:12])
                flag=v[:,-1].astype(bool)
                unshifted=np.where(flag,reduced,regular)
                routed=unshifted+2*flag
                np.testing.assert_array_equal(routed[~flag],regular[~flag])
                visits+=len(v)
                flags+=flag.sum()
                predictions.append([regular.mean(),unshifted.mean(),routed.mean(),(regular+2*flag).mean(),flag.mean()])
            row=dict(farm=farm,seed=seed,turbines=n,events=len(y),positive=y.sum(),visits=visits,flags=flags)
            for key,s in zip(('sequential','unshifted','routed','bonus_only','frequency'),np.array(predictions).T):
                a=cluster_ap(y,s,w)
                scores[key]=scores.get(key,0)+a/len(seeds)
                row[key]=a[0]
            rows.append(row)
        for key in ('sequential','unshifted','bonus_only','frequency'):
            d=scores['routed']-scores[key]
            lo,hi=np.percentile(d[1:],[.625,99.375])
            # Additional exploratory controls, separate family.
            target=summary if key in ('sequential','unshifted') else diagnostic
            target.append(dict(farm=farm,control=key,routed=scores['routed'][0],reference=scores[key][0],
                gain=d[0],lower=lo,upper=hi,omitted=int((~valid).sum())))
        # Post-hoc paired contrast, separate from the planned tests.
        diff=scores['unshifted']-scores['sequential']
        low,high=np.percentile(diff[1:],[1.25,98.75])
        exploratory.append(dict(farm=farm,gain=diff[0],lower=low,upper=high))
    pd.DataFrame(exploratory).to_csv(root/'results/exp122_unshifted.csv',index=False)
    assert len(source)==22 and sum(i['events'] for i in rows[::3])==73
    for suffix,values in [('masks',rows),('summary',summary),('diagnostic',diagnostic)]:
        df=pd.DataFrame(values)
        print(df.to_string(index=False))
        df.to_csv(root/f'results/exp122_{suffix}.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
