"""170 | Operating-condition-matched confirmation of flight alerts on the previously examined DS08 split."""
from exp165 import read,r,np,pd,sys,StandardScaler,PolynomialFeatures,Ridge,make_pipeline,LogisticRegression,expit,threadpool_limits

def study(x,d,f,audit=None,split=None):
    fit_end,cal_end=split or (45,65)
    sensors=x[:,4:18]
    w=x[:,18:22]
    fit=d.unit<=fit_end
    norm=make_pipeline(StandardScaler(),PolynomialFeatures(2),Ridge(alpha=10))
    norm.fit(w[fit],sensors[fit])
    z=pd.DataFrame(sensors-norm.predict(w)).groupby([d.unit,d.cycle]).mean().reset_index(drop=True)
    u=f.unit.to_numpy()
    train=u<=fit_end
    cal=(u>fit_end)&(u<=cal_end)
    test=u>cal_end
    y=f.rul.to_numpy()<=30
    # Exclude T24 and P24 as suspects in both groups.
    z=z.drop(columns=[0,7]).to_numpy()
    mode=f.cycle.to_numpy()%2
    obs=np.where(np.arange(12)//6==mode[:,None],z,np.nan)
    def history(span):
        h=pd.DataFrame(obs).groupby(u).ewm(span=span,adjust=False,ignore_na=True).mean()
        assert np.array_equal(h.index.get_level_values(1),np.arange(len(f)))
        return np.nan_to_num(h.to_numpy())
    fast=history(5)
    delta=fast-history(21)
    base=np.column_stack([np.nan_to_num(obs),fast,delta,mode])
    def estimate(X,mask=train):
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=2000))
        return clf.fit(X[mask],y[mask]).decision_function(X)
    pool=estimate(base)
    spec=np.choose(mode,[estimate(base,train&(mode==i)) for i in range(2)])
    extra=np.where(np.isnan(obs),z,0)
    current=expit(estimate(np.c_[extra,mode]))
    lev=expit(estimate(np.c_[extra,fast,mode]))
    trend=expit(estimate(np.c_[extra,fast,delta,mode]))
    def calls(idx):
        neg=idx&~y
        m=np.c_[pool,spec]
        m-=m[neg].max(axis=0)
        hi=m.max(axis=1)
        lo=m.min(axis=1)
        def margin(q):
            s=q*hi+(1-q)*lo
            return s-s[neg].max()
        o=margin(.75)>0
        maximum=hi>0
        gap=margin(.95)
        tilt=o|(maximum&(gap>0))
        ask=maximum&~tilt
        level=tilt|(ask&((current>=.75)|(lev>=.75)))
        return o,maximum,tilt,ask,level,maximum&~level,gap
    # Exactly the original 165 alert opportunities, no look-ahead.
    original=calls(cal)[1]
    def first(mask):
        return mask & (pd.Series(mask).groupby(u).cumsum().to_numpy()==1)
    protected=first(original&y)
    if split is None:
        assert sum(test&protected)==25 and sum(test&~y&original)==27
    # Estimate calibration first alerts without using the engine to set its reference cutoff.
    proto=np.zeros(len(u),bool)
    for engine in np.unique(u[cal]):
        proto[u==engine]=calls(cal&(u!=engine))[1][u==engine]
    firstcal=first(proto&y)
    # History from scheduled channels only, starting with the first ten flights.
    initial=np.where(f.cycle.to_numpy()[:,None]<=10,obs,np.nan)
    n=pd.DataFrame(np.isfinite(initial)).groupby(u).cumsum().to_numpy()
    anchor=pd.DataFrame(np.nan_to_num(initial)).groupby(u).cumsum().to_numpy()/np.maximum(1,n)
    valid=n>0
    def relative(current):
        return np.c_[np.where(valid,current-anchor,0),np.where(valid,fast-anchor,0),delta,mode]
    # High-thrust snapshots use the top quartile of throttle angle within the completed flight.
    residual=(sensors-norm.predict(w))[:,np.delete(np.arange(14),[0,7])]
    key=[d.unit,d.cycle]
    high=pd.Series(w[:,2]).groupby(key).rank(pct=True)>=.75
    high_z=pd.DataFrame(residual).where(np.broadcast_to(high.to_numpy()[:,None],residual.shape)).groupby(key).mean()
    assert np.array_equal(high_z.index.to_frame(index=False).values,f[['unit','cycle']].values)
    active=high_z.to_numpy()
    assert np.isfinite(active).all()
    scores=dict(raw=estimate(np.c_[z,fast,delta,mode]),
                relative=estimate(relative(z)),
                scheduled=estimate(relative(fast)),
                high_power=estimate(np.c_[relative(z),active-z]),
                mean=(lev+trend)/2,minimum=np.minimum(lev,trend))
    # Match to scheduled measurements from completed early flights of this unit.
    from scipy.spatial import cKDTree
    settings=StandardScaler().fit(w[fit]).transform(w)
    idx=pd.MultiIndex.from_frame(d[['unit','cycle']]).factorize(sort=False)[0]
    assert np.array_equal(f.unit.to_numpy()[idx],d.unit.to_numpy())
    assert np.array_equal(f.cycle.to_numpy()[idx],d.cycle.to_numpy())
    shifted=np.zeros_like(residual)
    dist=np.zeros((len(w),2))
    later=f.cycle.to_numpy()>10
    for engine in np.unique(u):
        rows=np.flatnonzero(u[idx]==engine)
        dest=rows[later[idx[rows]]]
        for g in range(2):
            src=rows[(~later[idx[rows]])&(mode[idx[rows]]==g)]
            assert len(src)>=5 and f.cycle.to_numpy()[idx[src]].max()<f.cycle.to_numpy()[idx[dest]].min()
            ds,js=cKDTree(settings[src]).query(settings[dest],k=5)
            block=slice(6*g,6*g+6)
            shifted[dest,block]=residual[dest,block]-residual[src[js],block].mean(axis=1)
            dist[dest,g]=ds.mean(axis=1)
    def average(arr):
        return pd.DataFrame(arr).groupby(idx).mean().to_numpy()
    change=average(shifted)
    def matched(a):
        h=pd.DataFrame(np.where(np.isfinite(obs)&later[:,None],a,np.nan)).groupby(u).ewm(span=5,adjust=False,ignore_na=True).mean()
        assert np.array_equal(h.index.get_level_values(1),np.arange(len(u)))
        return np.nan_to_num(h.to_numpy())
    history_change=matched(change)
    if split is None:
        assert not (original&test&~later).any()
    scores.update(matched=estimate(np.c_[change,history_change,delta,mode]),
                  matched_only=estimate(np.c_[change,mode]),
                  scheduled_match=estimate(np.c_[np.where(np.isfinite(obs),change,0),history_change,delta,mode]),
                  joint=estimate(np.c_[relative(z),change,history_change,average(dist)]))
    if split is not None:
        return audit(f,original,protected,scores,dist,pool,spec,proto)
    if audit is not None:
        return audit(f,original,protected,scores,average(dist),pool,spec)
    # Retrospective necessary conditions for ANY coordinatewise nondecreasing
    # confirmation policy on these scores at original calls.
    matrix=np.column_stack(list(scores.values()))
    ni=np.flatnonzero(test&original&~y)
    gi=np.flatnonzero(test&protected)
    dominates=(matrix[ni,None,:]>=matrix[gi][None,:,:]).all(axis=2)
    pairs=pd.DataFrame(dominates.astype(int),columns=[f'first_{u[i]}' for i in gi])
    pairs.insert(0,'cycle',f.cycle.to_numpy()[ni])
    pairs.insert(0,'engine',u[ni])
    pairs.to_csv(r/'exp170_dominance.csv',index=False)
    print('forced FP',dominates.any(axis=1).sum(),'dominated alerts',dominates.any(axis=0).sum())
    # A set of protected positives requires the union of their dominant
    # negative sets. Keep the greatest cardinality per union mask.
    masks=[sum(1<<int(i) for i in np.flatnonzero(col)) for col in dominates.T]
    states={0:0}
    for a in masks:
        for b,num in list(states.items()):
            if (a|b).bit_count()<=7:
                states[a|b]=max(states.get(a|b,0),num+1)
    print('ceiling at 7',max(states.values()))
    pd.DataFrame([dict(required_fp=int(dominates.any(axis=1).sum()),upper_bound=max(states.values()))]).to_csv(r/'exp170_limits.csv',index=False)
    rows=[]; bounds=[]
    def log(name,policy,flag,cut):
        assert (flag<=original).all()
        for e in np.unique(u[test]):
            k=u==e
            hit=k&flag&y
            delay=(f.cycle[hit].iloc[0]-f.cycle[k&protected].iloc[0]) if hit.any() else np.nan
            rows.append([name,policy,cut,e,sum(k&~y),sum(k&y),sum(k&flag&~y),sum(hit),sum(k&flag&protected),
                         sum(k&original&~flag&~y),sum(k&original&~flag&y),int(hit.any()),delay])
    log('reference','original',original,np.nan)
    for name,score in scores.items():
        # 165 reference is fitted to the negative maximum. Use ALL calibration
        # negatives for budget fitting to avoid an empty set of negative calls.
        neg=score[cal&~y]
        cut=np.sort(neg)[::-1][len(neg)//100]
        floor=np.nextafter(score[firstcal].min(),-np.inf)
        for policy,c in [('budget',cut),('protect',min(cut,floor))]:
            log(name,policy,original&(score>c),c)
        bad=score[test&original&~y]
        good=score[test&protected]
        bounds.append([name,sum(firstcal),sum(bad>=good.min()),sum(good>np.sort(bad)[::-1][7])])
    cols='score policy cutoff engine negatives positives fp tp kept cleared lost detected delay'.split()
    a=pd.DataFrame(rows,columns=cols)
    a.to_csv(r/'exp170_engines.csv',index=False)
    b=a.groupby(['score','policy'])[cols[4:-1]].sum()
    b['fpr']=b.fp/b.negatives
    b['recall']=b.tp/b.positives
    b['accuracy']=(b.tp+b.negatives-b.fp)/(b.positives+b.negatives)
    b['precision']=b.tp/(b.tp+b.fp)
    b['pass_both']=(b.fp<=7)&(b.kept==25)
    b.to_csv(r/'exp170_summary.csv')
    print(b[['fp','tp','kept','detected']].to_string())
    h=pd.DataFrame(bounds,columns='score cal_first min_fp_keep_all max_kept_at_7'.split())
    h.to_csv(r/'exp170_bounds.csv',index=False)
    print(h.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2): study(*read(sys.argv[1]))



