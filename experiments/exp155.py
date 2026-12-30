"""155. Compare shared confirmation with and without a within-engine reference."""
from exp154 import (np,pd,r,sys,TEST,CAL,FIT,ew,clf,replay,extract,binomtest,threadpool_limits)
methods=['adaptive','quarter','pool','equal','thermal','joint154','centered']

def revised(df,cols):
    d=replay(df,cols)
    u=df.unit.to_numpy()
    fit=np.isin(u,FIT)
    y=df.life.to_numpy()<=30
    x=(df[cols]-df.loc[fit,cols].mean())/df.loc[fit,cols].std()
    peers=x.drop(columns=['T30','Ps30'])
    blocks=[]
    for j,g in d.groupby('j'):
        g=g.copy()
        g['joint154']=g.adaptive
        rng=np.random.default_rng(154000+j)
        mask=rng.random(peers.shape).argsort(axis=1).argsort(axis=1)<6
        obs=peers.where(mask)
        base=obs.where(df.cycle<=10).groupby(u,sort=False).expanding().mean().droplevel(0)
        assert base.index.equals(obs.index)
        level=ew(obs,u,5)-base.fillna(0)
        gap=ew(obs,u,5)-ew(obs,u,16)
        def fit_scores(channels):
            X=np.column_stack([level[channels],gap[channels]])
            pool=clf(X,y,fit).decision_function(X)
            spec=np.zeros(len(y))
            for ix in [stable,~stable]:
                spec[ix]=clf(X,y,fit&ix).decision_function(X[ix])
            return pool,spec
        w=df[['alt','mach','tra','temp']]
        w=(w-w[fit].mean())/w[fit].std()
        prior=ew(w,u,5).groupby(u).shift()
        change=np.sqrt(((w-prior)**2).mean(axis=1)).fillna(np.inf).to_numpy()
        stable=change<=np.median(change[fit])
        pool,spec=fit_scores(['T48','T50'])
        full,fullspec=fit_scores(list(peers))
        quarter=.75*pool+.25*spec
        equal=(pool+spec)/2
        # replay preserves the original order within each target and perturbation.
        for target in ['T30','Ps30']:
            for kind in ['clean','bias','drift','intermittent']:
                use=~fit & ((df.cycle.to_numpy()>10) if kind!='clean' else True)
                rows=(g.target==target)&(g.kind==kind)
                ix=np.tile(np.flatnonzero(use),1 if kind=='clean' else 2)
                assert np.array_equal(g.loc[rows,'unit'],u[ix])
                assert np.array_equal(g.loc[rows,'life'],df.life.to_numpy()[ix])
                assert np.array_equal(g.loc[rows,'stable'],stable[ix])
                for key,val in dict(adaptive=np.where(stable,equal,quarter),quarter=quarter,pool=pool,equal=equal,
                     thermal=level[['T48','T50']].mean(axis=1).to_numpy(),
                     centered=np.where(stable,.5,.75)*full+np.where(stable,.5,.25)*fullspec).items():
                    g.loc[rows,key]=val[ix]
        blocks.append(g)
    return pd.concat(blocks)
 
def feasible(g,name):
    z=g[g.life>30]
    near=z.life<=45
    cap=[int(near.sum())//100,int((~near).sum())//100]
    a,b=0,0
    if a>cap[0] or b>cap[1]: return {}
    t=z[z.keep|z.extra]
    tab=pd.DataFrame(dict(score=t[name],near=(t.life<=45).astype(int),far=(t.life>45).astype(int)))
    options={}
    for score,x,y in tab.groupby('score').sum().iloc[::-1].itertuples():
        options[a+b]=score
        a+=x
        b+=y
        if a>cap[0] or b>cap[1]: break
    else:
        options[a+b]=-np.inf
    return options

def score(df,cols):
    d=revised(df,cols)
    dev=d[d.unit.isin(CAL)]
    test=d[d.unit.isin(TEST)]
    cuts={}
    for name in methods:
        opts=[feasible(g,name) for _,g in dev.groupby(['j','dirty'])]
        if any(not o for o in opts):
            raise ValueError('Fixed additions exceed the calibration budget')
        cuts[name]=max(o[max(o)] for o in opts)
    regime={}
    for name in methods:
        regime[name]=[max(g.loc[(g.life>30)&(g.keep|g.extra),name].max() for _,g in dev[dev.stable==st].groupby(['j','dirty']) if ((g.life>30)&(g.keep|g.extra)).any()) for st in [False,True]]
    pd.DataFrame(regime,index=['changing','stable']).to_csv(r/'exp155_regime.csv')
    print('calibration',cuts)
    tables=[]
    matches=[]
    for (j,dirty),g in test.groupby(['j','dirty']):
        opts={name:feasible(g,name) for name in methods}
        common=set.intersection(*(set(t) for t in opts.values()))
        matches.append([j,dirty,len(common),max(common) if common else -1])
        calls=[('frozen','retain',g.keep),('frozen','guard',g.keep|g.extra)]
        for name in methods:
            confirm=g.keep&(g[name]>cuts[name])
            calls.append(('frozen',name,(g.keep|g.extra)&(g[name]>cuts[name])))
            if name=='adaptive': calls.append(('frozen','confirm_only',confirm))
            calls.append(('regime',name,(g.keep|g.extra)&(g[name]>np.where(g.stable,regime[name][1],regime[name][0]))))
            if common:
                calls.append(('matched',name,(g.keep|g.extra)&(g[name]>opts[name][max(common)])))
        y=g.life<=30
        near=g.life.between(31,45)
        for mode,name,out in calls:
            m=pd.DataFrame(dict(n=~y,positive=y,tp=y&out,fp=~y&out,near=near,near_fp=near&out,
                    first=g['first'],first_lost=g['first']&~out,lost=y&g.keep&~out,recovered=y&~g.keep&out,
                    cleared=~y&g.keep&~out,added=~y&~g.keep&out,stable_count=g.stable))
            tables.append(m.groupby([g.unit,g.kind]).sum().reset_index().assign(j=j,dirty=dirty,method=name,mode=mode))
    cells=pd.concat(tables,ignore_index=True)
    cells.to_csv(r/'exp155_cells.csv',index=False)
    groups=cells.drop(columns=['unit','kind']).groupby(['mode','method','j','dirty']).sum().reset_index()
    groups['overall']=groups.fp/groups.n
    groups['near_rate']=groups.near_fp/groups.near
    groups['far_rate']=(groups.fp-groups.near_fp)/(groups.n-groups.near)
    groups['passed']=groups[['overall','near_rate','far_rate']].le(.01).all(axis=1)
    groups.to_csv(r/'exp155_conditions.csv',index=False)
    pd.DataFrame(matches,columns=['j','dirty','choices','matched_fp']).to_csv(r/'exp155_matching.csv',index=False)
    pd.Series(cuts,name='cut').rename_axis('method').to_csv(r/'exp155_cuts.csv')
    print(groups.groupby(['mode','method'])[['tp','fp','first','first_lost','lost','recovered','added','cleared','passed']].sum().to_string())
    diffs=[]
    for mode,block in cells.groupby('mode'):
        t=block.groupby(['unit','method']).first_lost.sum().unstack()
        delta=t.quarter-t.adaptive
        n=int((delta!=0).sum())
        p=binomtest(int((delta>0).sum()),n).pvalue if n else 1.
        diffs.append([mode,*delta.reindex(TEST).tolist(),n,p])
    pd.DataFrame(diffs,columns=['mode','unit11','unit14','unit15','non_ties','p']).to_csv(r/'exp155_sign.csv',index=False)
    print(diffs)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        score(*extract(sys.argv[1]))

