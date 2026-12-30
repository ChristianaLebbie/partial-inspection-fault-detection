"""149: compare causal confirmation scores under fixed band budgets."""
from exp146 import build,np,pd,r,data,apply_schedule,random_mix,load_cmapss,files,policies,SimpleNamespace,sys,threadpool_limits
from exp131 import Clf

def main(paths, sensitivity=False):
    raw=np.loadtxt(r.parent/'data/exp96_mirror.txt')
    cols=load_cmapss('FD001').X.columns
    peers=[c for c in cols if c not in ('m7','m12')]
    ds=SimpleNamespace(groups=load_cmapss('FD001').groups,y=raw[:,0])
    frame=pd.DataFrame(raw[:,5:],columns=[f'm{i}' for i in range(1,22)])[cols]
    engines=raw[:,0].astype(int)+200000
    cycles=raw[:,1].astype(int)
    life=pd.Series(engines).groupby(engines).cumcount(ascending=False).to_numpy()
    keys=engines*10000+cycles
    assert np.all(np.diff(keys)>0)
    source=data(131000)
    source=source[(source.part==0)&source.panel.isin([2,4])].reset_index(drop=True)
    init=source[source.cycle<=40]
    g=init.groupby(init.c1.round().astype(int))[peers]
    ref=g.mean(),g.std()
    xs=build(source,ref,peers)
    ys=source.rul.to_numpy().clip(max=100)
    print('extra source engines',source.engine.nunique(),'cycles',len(ys),flush=True)
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    matrices=[]
    parts=[]
    for label,path,offset in zip(['original','repeat','third','new','fresh'],paths,[13800,13900,14000,14200,14400]):
        for seed in range(131000,131003):
            d=apply_schedule(frame,random_mix(ds,seed+offset),ds.groups)
            d['engine']=engines
            d['cycle']=cycles
            d[['c1','c2','c3']]=raw[:,2:5]
            mat=build(d,ref,peers)
            j=len(matrices)
            matrices.append(mat)
            for file in files(path):
                s,target=file.stem.split('_')
                if int(s)!=seed: continue
                a=np.load(file)
                key=(a[:,0]*10000+a[:,1]).astype(int)
                assert np.array_equal(keys[d[target].notna()],np.unique(key))
                loc=np.searchsorted(keys,key)
                assert np.array_equal(life[loc]<=30,a[:,2]>0)
                keep=a[:,4]>0
                add=policies(a,lim.loc[seed,target])['agreement3']&~keep
                first=np.zeros(len(a),bool)
                q=np.flatnonzero(keep&(a[:,2]>0)&(a[:,3]==0))
                first[q[np.unique(a[q,0],return_index=True)[1]]]=True
                parts.append(pd.DataFrame(dict(j=np.int8(j),loc=loc.astype('i'),dirty=a[:,3]>0,keep=keep,add=add,first=first,intact=a[:,12]>0)))
        print('built',label,flush=True)
    v=pd.concat(parts,ignore_index=True)
    del parts
    v['u']=engines[v['loc']]
    v['life']=life[v['loc']]
    v['y']=v.life<=30
    folds=np.array_split(np.random.default_rng(140).permutation(np.unique(engines)),5)
    logs=[]
    bands=[]
    names=['baseline','smooth','boundary','combined']
    if sensitivity:
        names=['budget006','budget005','budget004']
    held=np.full((len(names),len(v)),np.nan)
    assigned=np.full(len(v),-1)
    for i,test in enumerate(folds):
        cal=folds[(i+1)%5]
        tr=~np.isin(engines,np.r_[test,cal])
        X=np.vstack([m[tr] for m in matrices[:3]]+[xs])
        Y=np.r_[np.tile(life[tr],3),ys]
        use=np.isin(engines,np.r_[test,cal])
        pred=np.full((3,len(matrices),len(life)),np.nan)
        for h,horizon in enumerate([30,45,30]):
            if sensitivity and h<2: continue
            model=Clf(max_iter=80 if h<2 else 140,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,early_stopping=False,random_state=147).fit(X,Y<=horizon,sample_weight=None if h<2 else np.where((Y>=16)&(Y<=45),4.,1.))
            for j,m in enumerate(matrices):
                if j<3: mask=use
                else: mask=np.isin(engines,test)
                pred[h,j,mask]=model.predict_proba(m[mask])[:,1]
        base=pred[:2].min(axis=0)
        # Past and current cycles only, reset at every engine.
        def smooth(x):
            return pd.DataFrame(x.T).groupby(engines,sort=False).ewm(span=5,adjust=False).mean().to_numpy().T
        selected=v.u.isin(test)
        assigned[selected]=i
        for h,score in enumerate([pred[2]]*3 if sensitivity else [base,smooth(base),pred[2],smooth((base+pred[2])/2)]):
            va=v[v.u.isin(cal)&(v.j<3)].copy()
            va['estimate']=score[va.j,va['loc']]
            assert va.estimate.notna().all()
            # Calibrate separately on each negative life band. The same cutoff
            # is used on all future observations without knowing future life.
            for (j,dirty,near),b in va[~va.y].groupby(['j','dirty',va.life<=45]):
                negative=b.loc[b.keep,'estimate']
                budget=len(b)*([6,5,4][h] if sensitivity else 8)//1000
                need=max(0,len(negative)+b['add'].sum()-budget)
                if need>len(negative):
                    raise ValueError('Additional calls alone exceed the band allowance')
                limit=np.nextafter(negative.nsmallest(need).max(),np.inf) if need else 0.
                assert (negative>=limit).sum()+b['add'].sum()<=budget
                logs.append([names[h],i,j,dirty,near,len(b),budget,limit])
            held[h,selected]=score[v.j[selected],v['loc'][selected]]
        print('fold',i,flush=True)
    assert np.isfinite(held).all() and (assigned>=0).all()
    cal=pd.DataFrame(logs,columns='method fold j dirty near negatives budget cutoff'.split())
    prefix='exp149_followup' if sensitivity else 'exp149'
    cal.to_csv(r/(prefix+'_thresholds.csv'),index=False)
    for h,name in enumerate(names):
        limits=cal[cal.method==name].groupby('fold').cutoff.max()
        out=(v.keep&(held[h]>=limits.loc[assigned].to_numpy()))|v['add']
        z=pd.DataFrame(dict(n=~v.y,fp=~v.y&out,tp=v.y&out,positive=v.y,
            lost=v.keep&v.y&~out,first=v['first'],first_lost=v['first']&~out,
            near=v.life.between(31,45),near_fp=v.life.between(31,45)&out,
            intact_lost=v.keep&v.y&~out&v.intact))
        m=z.groupby([v.j,v.dirty,v.u]).sum()
        t=m.groupby(level=[0,1]).sum()
        t['fpr']=t.fp/t.n
        t['near_rate']=t.near_fp/t.near
        t['far_rate']=(t.fp-t.near_fp)/(t.n-t.near)
        t['worst_engine']=(m.fp/m.n).groupby(level=[0,1]).max()
        t['engines_above']=((m.fp/m.n)>.01).groupby(level=[0,1]).sum()
        t['method']=name
        bands.append(t.reset_index())
        print(name,'maxima',t[['fpr','near_rate','far_rate','worst_engine','engines_above']].max().to_dict(), 'totals',t[['lost','first_lost','tp','fp']].sum().to_dict())
    pd.concat(bands).to_csv(r/(prefix+'_audit.csv'),index=False)
if __name__=='__main__':
    followup=sys.argv[-1]=='--followup'
    if followup: sys.argv.pop()
    assert len(sys.argv)==6
    with threadpool_limits(limits=1):
        main(sys.argv[1:],followup)
