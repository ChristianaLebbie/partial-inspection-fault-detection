"""Engine-disjoint schedule calibration. See validation/exp140_protocol.md."""
from exp139 import np,pd,r,files,policies,sys

def load(path):
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    blocks=[]
    for f in files(path):
        seed,target=f.stem.split('_')
        x=np.load(f)
        guard=policies(x,lim.loc[int(seed),target])['agreement3']
        old=x[:,4]>0
        support=(x[:,5]>0)|(x[:,11]>0)
        fixed=guard&(~old|support)
        score=x[:,4]+((x[:,5]+x[:,11])/2-x[:,4])/(1+np.exp(-x[:,6]))
        first=np.zeros(len(x),bool)
        eligible=np.flatnonzero(old&(x[:,2]==1)&(x[:,3]==0))
        assert np.all(np.diff(x[eligible,0]*10000+x[eligible,1])>0)
        first[eligible[np.unique(x[eligible,0],return_index=True)[1]]]=True
        blocks.append(pd.DataFrame(dict(u=x[:,0].astype(int),flag=x[:,6]>lim.loc[int(seed),target],seed=int(seed),y=x[:,2]>0,dirty=x[:,3]>0,
            intact=x[:,12]>0,old=old,guard=guard,fixed=fixed,raw=x[:,4],peer=score,first=first)))
    return pd.concat(blocks,ignore_index=True)

def calibrate(d,folds):
    rows=[]
    for i,test in enumerate(folds):
        for (seed,dirty),v in d[~d.u.isin(test)&~d.y].groupby(['seed','dirty']):
            for method in ['raise_raw','raw','peer','narrow','narrow_full']:
                floor=v.fixed if method!='raise_raw' else v.guard&~v.old
                if method.startswith('narrow'): floor=floor|(v.old&~v.flag)
                pool=v.loc[v.old&~floor,'peer' if method in ('peer','narrow','narrow_full') else 'raw'].to_numpy()
                budget=int((.01 if method=='narrow_full' else .008)*len(v))-floor.sum()
                cut=np.inf if budget<0 else -np.inf if budget>=len(pool) else np.partition(pool,-budget-1)[-budget-1]
                rows.append((i,seed,dirty,method,len(v),floor.sum(),budget,cut))
    t=pd.DataFrame(rows,columns='fold seed dirty method negatives protected remaining cutoff'.split())
    t.to_csv(r/'exp140_calibration.csv',index=False)
    return t.groupby(['fold','method']).cutoff.max()

def run(paths):
    d=load(paths[0])
    folds=np.array_split(np.random.default_rng(140).permutation(np.unique(d.u)),5)
    assert len(np.unique(d.u))==218
    cut=calibrate(d,folds)
    rows=[]
    for k,(group,path) in enumerate(zip(['complete','new_schedule','fresh_schedule'],paths)):
        if k: d=load(path)
        fold=d.u.map({u:i for i,ids in enumerate(folds) for u in ids})
        assert fold.notna().all()
        for name in ['original','guard','raise_raw','raw','peer','narrow','narrow_full']:
            if name=='original': out=d.old
            elif name=='guard': out=d.guard
            else:
                fixed=d.fixed if name!='raise_raw' else d.guard&~d.old
                if name.startswith('narrow'): fixed=fixed|(d.old&~d.flag)
                s=d.peer if name in ('peer','narrow','narrow_full') else d.raw
                out=fixed|(d.old&(s>fold.map(cut.xs(name,level=1))))
            lost=d.old&~out&d.y
            a=pd.DataFrame(dict(positive=d.y,negative=~d.y,tp=out&d.y,fp=out&~d.y,
                rescued=out&~d.old&d.y,lost=lost,intact_lost=lost&d.intact,
                first=d.first,first_lost=d.first&~out,added=out&~d.old&~d.y,cleared=~out&d.old&~d.y))
            for (seed,dirty),b in a.groupby([d.seed,d.dirty]):
                rows.append(dict(group=group,seed=seed,sample='corrupted' if dirty else 'clean',method=name,**b.sum().to_dict()))
        print(group,flush=True)
    t=pd.DataFrame(rows)
    t.to_csv(r/'exp140_schedules.csv',index=False)
    p=t.groupby(['group','sample','method']).sum(numeric_only=True).drop(columns='seed')
    p['far']=p.fp/p.negative
    p.to_csv(r/'exp140_results.csv')
    print(p[p.index.get_level_values("method").str.startswith("narrow")][['rescued','lost','intact_lost','first_lost','far']].to_string())

if __name__=='__main__':
    assert len(sys.argv)==4
    run(sys.argv[1:])

