"""Directional switching on held-out engines. See exp142_protocol.md."""
from exp139 import np,pd,r,sys,files
from exp135 import Clf,threadpool_limits

def load(path,label):
    limits=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    blocks=[]
    for f in files(path):
        seed,target=f.stem.split('_')
        x=np.load(f)
        old=x[:,4]>0
        switch=(x[:,6]>limits.loc[int(seed),target])&(old!=(x[:,5]>0))
        keys,idx,inv=np.unique(x[:,:2],axis=0,return_index=True,return_inverse=True)
        visits=pd.DataFrame({'engine':keys[:,0],'score':x[idx,5]})
        prev=visits.groupby('engine').score.shift(1).to_numpy()[inv.ravel()]
        first=np.zeros(len(x),bool)
        eligible=np.flatnonzero(old&(x[:,2]>0)&(x[:,3]==0))
        first[eligible[np.unique(x[eligible,0],return_index=True)[1]]]=True
        blocks.append(pd.DataFrame(dict(replay=label,seed=int(seed),dirty=x[:,3]>0,u=x[:,0].astype(int),
             truth=x[:,2]>0,old=old,eligible=switch,first=first,intact=x[:,12]>0,
             raw=x[:,4],omit=x[:,5],replace=x[:,11],detector=x[:,6],recent=x[:,7],
             gap=x[:,8],residual=x[:,9],sensor=x[:,10],previous=prev)))
    return pd.concat(blocks,ignore_index=True)

def main(paths):
    groups=['original','repeat','third','new']
    base=load(paths[0],groups[0])
    ids=np.unique(base.u)
    assert len(ids)==218
    folds=np.array_split(np.random.default_rng(140).permutation(ids),5)
    cols=['raw','omit','replace','detector','recent','gap','residual','sensor','previous']
    models=[]
    logs=[]
    for i,test in enumerate(folds):
        cal=folds[(i+1)%5]
        fit=base[base.eligible&~base.u.isin(np.r_[test,cal])]
        assert not set(fit.u)&set(np.r_[test,cal])
        h=Clf(max_iter=70,max_leaf_nodes=7,min_samples_leaf=60,l2_regularization=5,early_stopping=False,random_state=142).fit(fit[cols],fit.old!=fit.truth)
        cuts=[]
        for (seed,dirty),d in base[base.u.isin(cal)&~base.truth].groupby(['seed','dirty']):
            c=d[d.eligible]
            p=h.predict_proba(c[cols])[:,1] if len(c) else np.empty(0)
            pool=np.sort(p[c.old])[::-1]
            required=max(0,int(d.old.sum()+((p>.5)&~c.old).sum()-int(.009*len(d))))
            cut=1. if not required else (pool[required-1] if required<=len(pool) else 0.)
            cuts.append(cut)
            logs.append([i,seed,dirty,len(d),required,len(pool),cut])
        models.append((test,h,min(cuts)))
    pd.DataFrame(logs,columns='fold seed dirty negatives needed available max_cutoff'.split()).to_csv(r/'exp142_calibration.csv',index=False)
    rows=[]
    effects={}
    for label,path in zip(groups,paths):
        d=base if label=='original' else load(path,label)
        assert np.array_equal(np.unique(d.u),ids)
        p=np.full(len(d),-1.)
        cutoff=np.full(len(d),2.)
        for test,h,limit in models:
            q=d.u.isin(test)&d.eligible
            p[q]=h.predict_proba(d.loc[q,cols])[:,1]
            cutoff[q]=limit
        assert np.array_equal(p>=0,d.eligible)
        add=(p>.5)&~d.old
        for name,veto in [('retain',p>1),('symmetric',p>.5),('asymmetric',p>.9),('protected',p>1),('budget',p>=cutoff)]:
            out=d.old&~veto
            if name!='retain': out=out|add
            lost=d.old&~out&d.truth
            a=pd.DataFrame(dict(positives=d.truth,negatives=~d.truth,tp=out&d.truth,fp=out&~d.truth,
                 rescued=out&~d.old&d.truth,lost=lost,intact_lost=lost&d.intact,first=d.first,
                 first_lost=d.first&~out,added=out&~d.old&~d.truth,cleared=~out&d.old&~d.truth))
            for (seed,dirty),g in a.groupby([d.seed,d.dirty]):
                rows.append(dict(replay=label,seed=seed,dirty=dirty,method=name,**g.sum().to_dict()))
            if label=='new':
                effects[name]=((out!=d.truth).astype(int)).groupby(d.u).sum().reindex(ids).to_numpy()
    t=pd.DataFrame(rows)
    t.to_csv(r/'exp142_rates.csv',index=False)
    w=np.random.default_rng(142).multinomial(len(ids),np.ones(len(ids))/len(ids),10000)
    pairs=[]
    for ctrl in ['symmetric','retain','protected','budget']:
        delta=effects[ctrl]-effects['asymmetric']
        pairs.append([ctrl,delta.sum(),*np.percentile(w@delta,[2.5,97.5])])
    pd.DataFrame(pairs,columns='control errors_avoided lower upper'.split()).to_csv(r/'exp142_pairs.csv',index=False)
    print(pairs)
    t['rate']=t.fp/t.negatives*100
    t['pass']=t.rate<=1
    for z in (t,t[t.replay=='new']):
        print(z.groupby('method').agg({'rate':'max','pass':'sum','rescued':'sum','lost':'sum','intact_lost':'sum','first_lost':'sum','added':'sum','cleared':'sum'}).to_string())

if __name__=='__main__':
    assert len(sys.argv)==5
    with threadpool_limits(limits=1):
        main(sys.argv[1:])
