"""AI4I constrained mixtures. See exp61_protocol.md."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp59_fixed import (np,pd,root,load_ai4i,ai4i_realistic,apply_schedule,hidden_mask,
    visible_mask,StratifiedGroupKFold,past_features,kept_sensors,_cols,fit_predict,XGB,
    stack,average_precision_score)

def run(seed):
    assert 6100<=seed<6110
    d=load_ai4i()
    y,u=d.y,d.unit
    sch=np.asarray(ai4i_realistic(d,100+seed))
    hidden,visible=hidden_mask(d,sch),visible_mask(d,sch)
    assert not (hidden&visible).any() and np.all(y[hidden|visible]==1)
    x=apply_schedule(d.X,sch,d.groups)
    h=past_features(x,u,d.order,stats=('last','stale'))
    def fit(a,b):
        assert not np.intersect1d(u[a],u[b]).size
        out=[]
        for cols in ([],kept_sensors(x,h,y,a)):
            f=pd.concat([x,_cols(h,'last',cols),d.static.astype(float)],axis=1)
            out.append(fit_predict(f.iloc[a],y[a],f.iloc[b],seed,dict(XGB,n_jobs=1))[0])
        return np.column_stack(out)
    def logits(p):
        q=np.clip(p,1e-6,1-1e-6)
        return np.log(q/(1-q))
    methods=['current','history','stack','mixture60','maximum','protected']
    scores=np.full((len(y),6),np.nan)
    flags=np.zeros_like(scores,dtype=bool)
    folds=np.full(len(y),-1)
    weights=np.arange(21)/20
    audit=[]
    def candidates(p,stacked,group):
        left=p[:,0,None]*(1-weights)
        right=stacked[:,None]*weights
        boost=1+.25*((group=='B')&(p[:,1]>p[:,0]))
        return np.column_stack([left+p[:,1,None]*weights,
                                np.maximum(left,right),np.maximum(left,right*boost[:,None])])
    for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,u)):
        inner=list(StratifiedGroupKFold(4,shuffle=True,random_state=seed+1).split(tr,y[tr],u[tr]))
        v=np.full((len(tr),2),np.nan)
        for a,b in inner:
            v[b]=fit(tr[a],tr[b])
        assert np.isfinite(v).all()
        norm=y[tr]==0
        z=logits(v)
        cv=np.full(len(tr),np.nan)
        for a,b in inner:
            cv[b]=stack(z[a],y[tr[a]],z[b])
        assert np.isfinite(cv).all()
        scut=np.quantile(cv[norm],.99,method='higher')
        grid=candidates(v,cv,sch[tr])
        cut=np.quantile(grid[norm],.99,axis=0,method='higher')
        alarm=grid>cut
        hr=alarm[hidden[tr]].mean(0)
        vr=alarm[visible[tr]].mean(0)
        fa=100*alarm[norm].mean(0)
        def pick(lo,hi):
            return max((i for i in range(lo,hi) if vr[i]>=vr[0]-.01 and fa[i]<=1),
                       key=lambda i:(hr[i],vr[i],-fa[i],-i))
        ix=[pick(0,21),pick(21,42),pick(21,63)]
        for i in range(63):
            audit.append(dict(seed=seed,fold=k,candidate=i,weight=weights[i%21],hidden=hr[i],
                visible=vr[i],fa=fa[i],cut=cut[i],stack_cut=scut,mixture60=i==ix[0],
                maximum=i==ix[1],protected=i==ix[2]))
        test=fit(tr,te)
        scores[te,:2]=test
        scores[te,2]=stack(z,y[tr],logits(test))
        scores[te,3:]=candidates(test,scores[te,2],sch[te])[:,ix]
        flags[te]=scores[te]>np.r_[cut[0],cut[20],scut,cut[ix]]
        assert (folds[te]==-1).all()
        folds[te]=k
        print(seed,'completed fold',k+1,flush=True)
    assert np.isfinite(scores).all() and (folds>=0).all()
    rows=[]
    for j,m in enumerate(methods):
        f=flags[:,j]
        rows.append(dict(seed=seed,method=m,PR_AUC=average_precision_score(y,scores[:,j]),
            recall=f[y==1].mean(),FA_per100=100*f[y==0].mean(),hidden=f[hidden].mean(),visible=f[visible].mean()))
    stem=f'exp61_ai4i_seed{seed}'
    dest=root/'results'/(stem+'.csv')
    pd.DataFrame(audit).to_csv(dest.with_name(stem+'_choices.csv'),index=False)
    np.savez_compressed(dest.parent/'predictions'/(stem+'.npz'),scores=scores,alarm=flags,
        y=y,unit=u,fold=folds,methods=methods,hidden=hidden,visible=visible)
    tmp=dest.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    tmp.rename(dest)

if __name__=='__main__':
    run(int(sys.argv[1]))
