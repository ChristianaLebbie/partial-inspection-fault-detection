"""Causal RUL confirmation with optional C-MAPSS source augmentation."""
from exp131 import np,pd,r,data,apply_schedule,random_mix,load_cmapss,Reg,threadpool_limits
from exp139 import files,policies
from types import SimpleNamespace
import sys

def build(d,ref,peers):
    u=d.engine.to_numpy()
    mode=d.c1.round().astype(int)
    mu,sd=ref
    z=(d[peers]-mu.loc[mode].to_numpy())/sd.loc[mode].to_numpy()
    assert not np.isinf(z.to_numpy()).any()
    # Every row is causal. Source and target use the same measurement groups.
    def smooth(span):
        v=z.groupby(u,sort=False).ewm(span=span,adjust=False,ignore_na=True).mean().droplevel(0)
        assert v.index.equals(d.index)
        return v
    level=smooth(9)
    slow=smooth(45)
    gap=level-slow
    vel=level-level.groupby(u).shift(12)
    acc=vel-vel.groupby(u).shift(12)
    start=z.where(d.cycle<=25).groupby(u,sort=False).expanding().mean().droplevel(0)
    assert start.index.equals(d.index)
    X=np.column_stack([d[['c1','c2','c3','cycle']],level,gap,vel,acc,level-start])
    return X.astype('f')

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
    rows=[]
    logs=[]
    for name in ['level','trend','augmented']:
        width=4+len(peers) if name=='level' else xs.shape[1]
        outputs=np.full((2,len(v)),False)
        for i,test in enumerate(folds):
            cal=folds[(i+1)%5]
            tr=~np.isin(engines,np.r_[test,cal])
            X=np.vstack([m[tr,:width] for m in matrices[:3]])
            Y=np.tile(life[tr].clip(max=100),3)
            if name=='augmented':
                X=np.vstack([X,xs])
                Y=np.r_[Y,ys]
            model=Reg(max_iter=100,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,early_stopping=False,random_state=146).fit(X,Y)
            pred=np.empty((len(matrices),len(life)))
            use=np.isin(engines,np.r_[test,cal])
            for j,m in enumerate(matrices):
                pred[j,use]=model.predict(m[use,:width])
            va=v[v.u.isin(cal)&(v.j<3)].copy()
            va['estimate']=pred[va.j,va['loc']]
            cap=va.loc[va.keep&va.y,'estimate'].max()
            limits=[]
            for _,b in va[~va.y].groupby(['j','dirty']):
                neg=b.loc[b.keep,'estimate']
                need=max(0,len(neg)+b['add'].sum()-int(.009*len(b)))
                assert need<=len(neg)
                limits.append(np.nextafter(neg.nlargest(need).min(),-np.inf) if need else np.inf)
            threshold=min(limits)
            logs.append([name,i,cap,threshold])
            selected=v.keep&v.u.isin(test)
            values=pred[v.j[selected],v['loc'][selected]]
            outputs[0,selected]=values>cap
            outputs[1,selected]=values>threshold
        for h,mode in enumerate(['protect','budget']):
            drop=outputs[h]
            assert not (drop&~v.keep).any()
            out=(v.keep&~drop)|v['add']
            z=pd.DataFrame(dict(n=~v.y,fp=~v.y&out,original_fp=~v.y&v.keep,positives=v.y,tp=v.y&out,
                recovered=v.y&v['add'],added=~v.y&v['add'],lost=v.y&drop,cleared=~v.y&drop,
                first=v['first'],first_lost=v['first']&drop,intact_lost=drop&v.y&v.intact,
                near=v.life.between(31,45),near_fp=v.life.between(31,45)&out,near_cleared=v.life.between(31,45)&drop))
            t=z.groupby([v.j,v.dirty]).sum().reset_index()
            t['rate']=t.fp/t.n
            t['model']=name
            t['mode']=mode
            rows.append(t)
            print(name,mode,(t.rate<=.01).sum(),t.rate.max(),t.lost.sum(),t.cleared.sum(),flush=True)
    pd.concat(rows).to_csv(r/'exp146_results.csv',index=False)
    pd.DataFrame(logs,columns='model fold protect_cut budget_cut'.split()).to_csv(r/'exp146_calibration.csv',index=False)

if __name__=='__main__':
    assert len(sys.argv)==6
    with threadpool_limits(limits=1):
        main(sys.argv[1:])
