"""166 | Two-way review of flight alerts on the previously examined DS08 split."""
from exp165 import read,r,np,pd,sys,StandardScaler,PolynomialFeatures,Ridge,make_pipeline,LogisticRegression,expit,threadpool_limits

def study(x,d,f):
    sensors=x[:,4:18]
    w=x[:,18:22]
    fit=d.unit<=45
    norm=make_pipeline(StandardScaler(),PolynomialFeatures(2),Ridge(alpha=10))
    norm.fit(w[fit],sensors[fit])
    z=pd.DataFrame(sensors-norm.predict(w)).groupby([d.unit,d.cycle]).mean().reset_index(drop=True)
    u=f.unit.to_numpy()
    train=u<=45
    cal=(u>45)&(u<=65)
    test=u>65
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
    from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
    orig=calls(cal)[1]
    query=orig|(expit(np.maximum(pool,spec))>=.25)
    first=np.zeros(len(u),bool)
    for engine in np.unique(u[test]):
        first[np.flatnonzero((u==engine)&orig&y)[0]]=True
    def dual(X):
        params=dict(max_iter=120,max_leaf_nodes=12,min_samples_leaf=25,
                    l2_regularization=5,early_stopping=False,random_state=166)
        prob=HistGradientBoostingClassifier(**params).fit(X[train],y[train]).predict_proba(X)[:,1]
        life=HistGradientBoostingRegressor(**params).fit(X[train],f.rul.to_numpy()[train]).predict(X)
        return prob,expit((30-life)/5)
    X=np.c_[z,fast,delta,mode]
    prob,time_score=dual(np.c_[X,f.cycle])
    no_age=sum(dual(X))/2
    scores=dict(two_way=(prob+time_score)/2,no_age=no_age,urgency=prob,remaining=time_score,
                mean=(lev+trend)/2,minimum=np.minimum(lev,trend),current=current)
    def threshold(score):
        a=np.sort(score[cal&~y&query])[::-1]
        return a[min(len(a)-1,int((cal&~y).sum()//100))]
    flags={'original':orig}
    checks=[]
    for name,score in scores.items():
        cut=threshold(score)
        flags[name]=query&(score>cut)
        neg=np.sort(score[test&~y&query])[::-1]
        # Post hoc feasibility only, not a fitted cutoff.
        worst=score[first].min()
        checks.append([name,cut,int(sum(flags[name]&cal&~y)),int(sum(neg>=worst)),
                       int(sum(score[first]>neg[7])) if len(neg)>7 else 25])
    flags['veto_only']=orig&flags['two_way']
    flags['rescue_only']=orig|flags['two_way']
    pd.DataFrame(checks,columns='method cutoff cal_fp min_fp_keep_all max_first_at_budget'.split()).to_csv(r/'exp166_bounds.csv',index=False)
    rows=[]
    timing=[]
    for engine in np.unique(u[test]):
        k=u==engine
        def count(x): return int(sum(k&x))
        for name,v in flags.items():
            hit=k&y&v
            timing.append([engine,name,int(f.cycle[k&first].iloc[0]),int(f.cycle[hit].iloc[0]) if hit.any() else None])
            rows.append([engine,name,count(y),count(~y),count(v&y),count(v&~y),count(first&v),
                         count(orig&~v&~y),count(orig&~v&y),count(~orig&v&y),count(~orig&v&~y),
                         count(query) if name!='original' else 0,int(count(v&y)>0)])
    timing=pd.DataFrame(timing,columns=['engine','method','reference_cycle','first_cycle'])
    timing['delay']=timing.first_cycle-timing.reference_cycle
    timing.to_csv(r/'exp166_timing.csv',index=False)
    d=pd.DataFrame(rows,columns='engine method positive negative tp fp kept cleared lost recovered added reviews detected'.split())
    d.to_csv(r/'exp166_engines.csv',index=False)
    out=d.groupby('method')[list(d.columns[2:])].sum()
    out['fpr']=out.fp/out.negative
    out.to_csv(r/'exp166_summary.csv')
    print(out.to_string())
    ix=test&((orig&~y)|first)
    f.assign(first=first,original=orig,review=flags['two_way'],pool_probability=expit(pool),
             level=lev,trend=trend,review_score=scores['two_way']).loc[ix].to_csv(r/'exp166_events.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2): study(*read(sys.argv[1]))

