"""168 | Paired injected sensor faults on the previously examined DS08 split."""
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
    # hs and life define evaluation strata only.
    hs=d.assign(hs=x[:,3]).groupby(['unit','cycle']).hs.mean().to_numpy()
    z=z.drop(columns=[0,7]).to_numpy()
    mode=f.cycle.to_numpy()%2
    measured=np.arange(12)//6==mode[:,None]
    def design(v):
        obs=np.where(measured,v,np.nan)
        def smooth(span):
            h=pd.DataFrame(obs).groupby(u).ewm(span=span,adjust=False,ignore_na=True).mean()
            assert np.array_equal(h.index.get_level_values(1),np.arange(len(f)))
            return np.nan_to_num(h.to_numpy())
        fast=smooth(5)
        return np.column_stack([np.nan_to_num(obs),fast,fast-smooth(21),mode])
    X=design(z)
    models=[]
    for mask in [train,train&(mode==0),train&(mode==1)]:
        models.append(make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000)).fit(X[mask],y[mask]))
    def score(v):
        a=design(v)
        p,q,h=[m.decision_function(a) for m in models]
        return np.c_[p,np.where(mode==0,q,h)]
    raw=score(z)
    cuts=raw[cal&~y].max(axis=0)
    def alert(s): return (s>cuts).any(axis=1)
    ref=alert(raw)
    first=np.zeros(len(u),bool)
    for e in np.unique(u[test]):
        first[np.flatnonzero((u==e)&ref&y)[0]]=True
    assert (sum(test&ref&y),sum(test&ref&~y),sum(first))==(582,27,25)
    stage=np.where(y,'urgent',np.where(hs==1,'healthy','early'))
    from sklearn.ensemble import HistGradientBoostingClassifier
    # Separate urgency gate fit only on observed companions and scheduled history.
    def companions(a):
        return a[:,[k for k in range(a.shape[1]) if k not in (0,6,12,18,24,30)]]
    gate=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=12,l2_regularization=5,early_stopping=False,random_state=167).fit(companions(X[train]),y[train])
    risk=gate.predict_proba(companions(X))[:,1]
    gate_cut=np.sort(risk[cal&~y])[::-1][sum(cal&~y)//100]
    # Channel-conditional prediction before flight averaging.
    # Keep operating conditions and the five scheduled peers only.
    cols=np.delete(np.arange(14),[0,7])
    ix=pd.MultiIndex.from_frame(d[['unit','cycle']]).factorize(sort=False)[0]
    assert np.array_equal(f.unit.to_numpy()[ix],d.unit.to_numpy())
    assert np.array_equal(f.cycle.to_numpy()[ix],d.cycle.to_numpy())
    def avg(raw):
        return np.bincount(ix,weights=raw)/np.bincount(ix)
    strict=risk[cal&~y].max()
    rows=[]; detectors=[]
    for target in [0,6]:
        take=mode==target//6
        others=np.arange(target+1,target+6)
        inputs=np.c_[w,sensors[:,cols[others]]]
        subset=np.flatnonzero(train[ix]&take[ix])[::5]
        model=make_pipeline(StandardScaler(),PolynomialFeatures(3,include_bias=False),
                            StandardScaler(),Ridge(alpha=.1)).fit(inputs[subset],sensors[subset,cols[target]])
        predicted=np.empty(len(ix))
        for i in range(0,len(ix),10000):
            predicted[i:i+10000]=model.predict(inputs[i:i+10000])
        expected=avg(predicted)-avg(norm.predict(w)[:,cols[target]])
        sd=z[train&(f.cycle.to_numpy()<=10)&take,target].std()
        threshold=np.quantile(abs(z[cal&take,target]-expected[cal&take]),.99)
        # Exploratory time comparison. Estimate robust short-term innovation.
        def innovation(v):
            a=pd.Series(v[take])
            groups=u[take]
            prior=a.groupby(groups).transform(lambda g:g.shift().rolling(3,min_periods=1).median())
            out=np.full(len(u),np.nan)
            out[take]=a-prior
            return out
        innovation_cut=np.nanquantile(abs(innovation(z[:,target]-expected)[cal&take]),.99)
        for kind in ['clean','bias','drift','intermittent']:
            for sign in ([0] if kind=='clean' else [-1,1]):
                corrupt=z.copy()
                hit=test&take
                visit=pd.Series(hit.astype(int)).groupby(u).cumsum().to_numpy()
                strength=np.ones(len(u))
                if kind=='drift': strength=np.minimum(visit/20,1)
                if kind=='intermittent': strength=np.random.default_rng(167+target).random(len(u))<.35
                amplitude=sign*4*sd*strength*hit
                corrupt[:,target]+=amplitude
                fault=amplitude!=0
                flag=hit&(abs(corrupt[:,target]-expected)>threshold)
                if target==0:
                    residual=corrupt[:,target]-expected
                    change=innovation(residual)
                    flag=hit&(abs(change)>innovation_cut)
                    expected_local=corrupt[:,target]-change
                else:
                    expected_local=expected
                fixed=corrupt.copy()
                fixed[flag,target]=expected_local[flag]
                baseline=alert(score(corrupt))
                corrected=alert(score(fixed))
                for label in ['healthy','early','urgent']:
                    k=hit&(stage==label)
                    detectors.append([target,kind,sign,label,sd,innovation_cut if target==0 else threshold,sum(k),sum(k&fault),sum(k&fault&flag),sum(k&~fault&flag)])
                for name,v in dict(retain=baseline,replace=corrected,confirm=corrected&(risk>gate_cut),companion=risk>gate_cut,strict=corrected&(risk>strict)).items():
                    for e in np.unique(u[test]):
                        k=u==e
                        def n(a): return int(sum(k&a))
                        rows.append([target,kind,sign,name,e,n(y),n(~y),n(v&y),n(v&~y),n(v&first),
                            n(v&(stage=='early')),n(v&(stage=='healthy')),n((baseline!=y)&(v==y)),n((baseline==y)&(v!=y)),n(baseline&y&~v),n(~baseline&y&v)])
    a=pd.DataFrame(rows,columns='target kind sign rule engine positive negative tp fp kept early healthy corrections harms lost recovered'.split())
    b=pd.DataFrame(detectors,columns='target kind sign stage sd cutoff observed injected detected false_flags'.split())
    for frame in [a,b]: frame['target']=frame.target.map({0:'T30',6:'Ps30'})
    a.to_csv(r/'exp168_time_engines.csv',index=False)
    b.to_csv(r/'exp168_time_detector.csv',index=False)
    c=a.groupby(['target','kind','sign','rule'])[list(a.columns[5:])].sum()
    c['fpr']=c.fp/c.negative
    c['pass_both']=(c.kept==25)&(c.fpr<=.01)
    c.to_csv(r/'exp168_time_summary.csv')
    print(c.loc['T30','clean'].to_string())
    print(c.groupby('rule')[['fp','kept','pass_both']].agg(['min','max']))
    print(b.groupby('kind')[['observed','injected','detected','false_flags']].sum())
if __name__=='__main__':
    with threadpool_limits(2): study(*read(sys.argv[1]))

