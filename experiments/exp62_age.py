"""Development only. No test labels are used to set thresholds."""
from exp59_fixed import (np,pd,sys,root,load_ai4i,random_mix,apply_schedule,
    hidden_mask,visible_mask,past_features,kept_sensors,_cols,fit_predict,
    XGB,stack,StratifiedGroupKFold,average_precision_score)
from pfi.schedules import round_robin

def run(schedule,seed):
    ds=load_ai4i()
    y,u=ds.y,ds.unit
    sch={'random':random_mix,'rotating':round_robin}[schedule](ds,seed+100)
    x=apply_schedule(ds.X,sch,ds.groups)
    h=past_features(x,u,ds.order)
    missing=x.isna().values
    age=h[['stale_'+c for c in x.columns]].values
    features=np.column_stack([missing*np.log1p(np.nan_to_num(age)),missing & np.isnan(age)])
    hidden,visible=hidden_mask(ds,sch),visible_mask(ds,sch)
    assert not (hidden & visible).any()
    methods=['current','history','fixed_history','stack','fixed_stack','age_main',
             'age_interaction','shuffled','mixture60','protected61']
    scores=np.full((len(y),len(methods)),np.nan)
    flags=np.zeros_like(scores,dtype=bool)
    folds=np.full(len(y),-1)
    cuts=[]
    def fit(a,b):
        assert not np.intersect1d(u[a],u[b]).size
        out=[]
        for cols in ([],kept_sensors(x,h,y,a),['air','proc','wear']):
            f=pd.concat([x,_cols(h,'last',cols),ds.static.astype(float)],axis=1)
            out.append(fit_predict(f.iloc[a],y[a],f.iloc[b],seed,dict(XGB,n_jobs=1))[0])
        return np.column_stack(out)
    def split(idx,n,s):
        return StratifiedGroupKFold(n,shuffle=True,random_state=s).split(idx,y[idx],u[idx])
    for k,(tr,te) in enumerate(split(np.arange(len(y)),5,seed)):
        a,b=next(split(tr,4,seed+1))
        train,cal=tr[a],tr[b]
        assert not np.intersect1d(u[train],u[cal]).size
        target=np.r_[cal,te]
        inner=list(split(train,4,seed+2))
        v=np.full((len(train),3),np.nan)
        for a,b in inner:
            v[b]=fit(train[a],train[b])
        test=fit(train,target)
        rng=np.random.default_rng(seed*10+k)
        def design(p,idx):
            q=np.clip(p,1e-6,1-1e-6)
            z=np.log(q/(1-q))
            base=z[:,:2]
            f=features[idx]
            def interact(g):
                return np.c_[base,g,g*(base[:,1:2]-base[:,0:1])]
            return [base,z[:,[0,2]],np.c_[base,f],interact(f),interact(rng.permutation(f))]
        inputs=design(v,train)
        preds=[stack(l,y[train],r) for l,r in zip(inputs,design(test,target))]
        cv=np.full(len(train),np.nan)
        for a,b in inner:
            cv[b]=stack(inputs[0][a],y[train[a]],inputs[0][b])
        def grid(p,s,idx):
            w=np.arange(21)/20
            left=p[:,0,None]*(1-w)
            right=s[:,None]*w
            boost=1+.25*((sch[idx]=='B')&(p[:,1]>p[:,0]))
            return np.c_[left+p[:,1,None]*w,np.maximum(left,right),np.maximum(left,right*boost[:,None])]
        g=grid(v,cv,train)
        normal=y[train]==0
        alarm=g>np.quantile(g[normal],.99,axis=0,method='higher')
        hr,vr,fa=alarm[hidden[train]].mean(0),alarm[visible[train]].mean(0),alarm[normal].mean(0)
        def pick(start,end):
            return max((i for i in range(start,end) if vr[i]>=vr[0]-.01 and fa[i]<=.01),
                       key=lambda i:(hr[i],vr[i],-fa[i],-i))
        chosen=[pick(0,21),pick(21,63)]
        p=np.column_stack([test,*preds,grid(test,preds[0],target)[:,chosen]])
        cutoff=np.quantile(p[:len(cal)][y[cal]==0],.99,axis=0,method='higher')
        cuts.append(cutoff)
        assert (folds[te]==-1).all()
        folds[te]=k
        scores[te]=p[len(cal):]
        flags[te]=scores[te]>cutoff
        print(schedule,seed,k+1,flush=True)
    assert np.isfinite(scores).all() and (folds>=0).all()
    rows=[]
    for j,m in enumerate(methods):
        f=flags[:,j]
        rows.append(dict(schedule=schedule,seed=seed,method=m,
            PR_AUC=average_precision_score(y,scores[:,j]),hidden=f[hidden].mean(),
            visible=f[visible].mean(),FA_per100=100*f[y==0].mean(),recall=f[y==1].mean()))
    dest=root/'results'/f'exp62_{schedule}_{seed}.csv'
    pred=dest.parent/'predictions'
    pred.mkdir(exist_ok=True)
    np.savez_compressed(pred/(dest.stem+'.npz'),scores=scores,alarm=flags,y=y,
        unit=u,fold=folds,methods=methods,hidden=hidden,visible=visible,cuts=cuts,ages=features)
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.replace(dest)

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
