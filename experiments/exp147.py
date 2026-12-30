"""Three-level equipment decisions. See validation/exp147_protocol.md."""
from exp146 import build,np,pd,r,data,apply_schedule,random_mix,load_cmapss,files,policies,SimpleNamespace,sys,threadpool_limits
from exp131 import Clf

def main(paths):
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
                parts.append(pd.DataFrame(dict(j=j,loc=loc,dirty=a[:,3]>0,keep=keep,add=add,first=first,intact=a[:,12]>0)))
        print('built',label,flush=True)
    v=pd.concat(parts,ignore_index=True)
    del parts
    v['u']=engines[v['loc']]
    v['life']=life[v['loc']]
    v['y']=v.life<=30
    folds=np.array_split(np.random.default_rng(140).permutation(np.unique(engines)),5)
    logs=[]
    # mode order: unchanged warnings, calibration protection, 0.8%, 0.9%
    drops=np.zeros((4,len(v)),dtype=bool)
    advisory=np.zeros(len(v),bool)
    for i,test in enumerate(folds):
        cal=folds[(i+1)%5]
        tr=~np.isin(engines,np.r_[test,cal])
        X=np.vstack([m[tr] for m in matrices[:3]]+[xs])
        Y=np.r_[np.tile(life[tr],3),ys]
        use=np.isin(engines,np.r_[test,cal])
        pred=np.full((2,len(matrices),len(life)),np.nan)
        for h,horizon in enumerate([30,45]):
            model=Clf(max_iter=80,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,early_stopping=False,random_state=147).fit(X,Y<=horizon)
            for j,m in enumerate(matrices):
                if j<3: mask=use
                else: mask=np.isin(engines,test)
                pred[h,j,mask]=model.predict_proba(m[mask])[:,1]
        pred.sort(axis=0)
        va=v[v.u.isin(cal)&(v.j<3)].copy()
        va['estimate']=pred[0,va.j,va['loc']]
        assert va.estimate.notna().all()
        caps=[0.,va.loc[va.keep&va.y,'estimate'].min()]
        for rate in [.008,.009]:
            limits=[]
            for _,b in va[~va.y].groupby(['j','dirty']):
                neg=b.loc[b.keep,'estimate']
                need=max(0,len(neg)+b['add'].sum()-int(rate*len(b)))
                assert need<=len(neg)
                limits.append(np.nextafter(neg.nsmallest(need).max(),np.inf) if need else 0.)
            caps.append(max(limits))
        logs.append([i,*caps])
        selected=v.u.isin(test)
        vi=v.loc[selected]
        score=pred[:,vi.j,vi['loc']]
        assert np.isfinite(score).all() and (score[0]<=score[1]).all()
        advisory[selected]=score[1]>=.5
        for h,cap in enumerate(caps):
            drops[h,selected]=vi.keep&(score[0]<cap)
        print('fold',i,caps,flush=True)
    rows=[]
    for h,mode in enumerate(['preserve','calibration_guard','budget008','budget009']):
        drop=drops[h]
        urgent=(v.keep&~drop)|v['add']
        watch=~urgent&(drop|advisory)
        routine=~(urgent|watch)
        near=v.life.between(31,45)
        z=pd.DataFrame(dict(n=~v.y,positives=v.y,fp=~v.y&urgent,tp=v.y&urgent,
            original_fp=v.keep&~v.y,original_tp=v.keep&v.y,recovered=v.y&v['add'],added=~v.y&v['add'],
            lost=drop&v.y,cleared=drop&~v.y,first=v['first'],first_lost=v['first']&drop,
            intact_lost=drop&v.y&v.intact,near=near,near_fp=near&urgent,near_watch=near&watch,
            distant_watch=(v.life>45)&watch,positive_watch=v.y&watch,routine=routine,watch=watch))
        t=z.groupby([v.j,v.dirty]).sum().reset_index()
        t['rate']=t.fp/t.n
        t['either_rate']=(t.fp+t.near_watch+t.distant_watch)/t.n
        t['mode']=mode
        rows.append(t)
        print(mode,(t.rate<=.01).sum(),t.rate.max(),t.lost.sum(),t.first_lost.sum(),flush=True)
    pd.concat(rows).to_csv(r/'exp147_results.csv',index=False)
    pd.DataFrame(logs,columns='fold preserve calibration_guard budget008 budget009'.split()).to_csv(r/'exp147_calibration.csv',index=False)
if __name__=='__main__':
    assert len(sys.argv)==6
    with threadpool_limits(limits=1):
        main(sys.argv[1:])
