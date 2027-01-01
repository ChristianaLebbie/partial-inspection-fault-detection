"""Before 176: additional same-flight sensor evidence; no change to the original rule."""
from exp170 import (study,read,r,np,pd,sys,StandardScaler,PolynomialFeatures,Ridge,
                    make_pipeline,LogisticRegression,threadpool_limits)


def measurements(x,d,f):
    w=x[:,18:22]
    raw=x[:,4:18]
    fit=d.unit<=45
    norm=make_pipeline(StandardScaler(),PolynomialFeatures(2),Ridge(alpha=10))
    residual=pd.DataFrame(raw-norm.fit(w[fit],raw[fit]).predict(w))
    keys=[d.unit,d.cycle]
    g=residual.groupby(keys)
    rank=pd.Series(w[:,2]).groupby(keys).rank(pct=True)
    def part(mask):
        return residual.loc[mask].groupby(keys).mean()
    blocks=[g.mean(),g.std(),part(rank>=.75)-part(rank<=.25)]
    for b in blocks:
        assert np.array_equal(b.index.to_frame(index=False).values,f[['unit','cycle']].values)
        assert np.isfinite(b.values).all()
    return np.stack([b.values for b in blocks],axis=2)


def audit(f,original,protected,scores,dist,pool,spec,proto):
    u=f.unit.to_numpy()
    c=f.cycle.to_numpy()
    phase=c%2
    y=f.rul.to_numpy()<=30
    train=u<=45
    cal=(u>45)&(u<=65)
    test=u>65
    neg=cal&~y
    firstcal=proto&cal&y
    firstcal&=pd.Series(firstcal).groupby(u).cumsum().to_numpy()==1
    first=test&protected
    bad=test&original&~y
    assert (sum(firstcal),sum(first),sum(bad),sum(test&~y),sum(test&original&y))==(20,25,27,772,582)
    assert sum(bad&(u==74))==17 and c[first&(u==74)].item()==65
    peers=np.delete(np.arange(14),[0,7])
    opposite=np.where(np.arange(12)//6!=phase[:,None],data[:,peers,0],0)
    extra=np.concatenate([np.where(np.arange(12)//6!=phase[:,None],data[:,peers,k],0)
                          for k in range(3)],axis=1)
    assert np.array_equal(extra[:,:12],opposite)
    pair=data[:,[0,7]].reshape(len(u),6)
    methods={'pair':(pair,2),'T24':(data[:,0],1),'P24':(data[:,7],1),
             'opposite':(extra,6),'combined':(np.c_[pair,extra],8)}
    rows=[]
    bounds=[]
    trace=f.loc[bad|first].copy()
    trace['first']=first[bad|first]
    matrix=[]
    for name,(v,cost) in methods.items():
        X=np.c_[v,phase]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
        s=model.fit(X[train],y[train]).decision_function(X)
        assert np.isfinite(s).all()
        matrix.append(s)
        trace[name]=s[bad|first]
        budget=np.sort(s[neg])[::-1][sum(neg)//100]
        protect=min(budget,np.nextafter(s[firstcal].min(),-np.inf))
        for policy,cut in [('budget',budget),('protect',protect)]:
            a=original&(s>cut)
            hit=a&test&y
            fp=a&bad
            rows.append([name,policy,cut,cost*sum(test&original),sum(neg&(s>cut)),sum(firstcal&(s>cut)),
                         sum(fp),sum(fp&(u==74)),sum(first&a),sum(first&a&(u==74)),sum(hit),
                         len(np.unique(u[hit])),sum(fp)<=7 and sum(first&a)==25])
        forced=bad&(s>=s[first].min())
        bounds.append([name,sum(forced),sum(forced&(u==74)),sum(s[first]>np.sort(s[bad])[::-1][7])])
    m=np.stack(matrix,axis=1)
    dom=(m[bad,None,:]>=m[first][None,:,:]).all(axis=2)
    forced=dom.any(axis=1)
    # Exact ceiling for monotone decisions via unions of forced negative sets.
    states={0:0}
    for col in dom.T:
        mask=sum(1<<int(i) for i in np.flatnonzero(col))
        for key,n in list(states.items()):
            union=key|mask
            if union.bit_count()<=7:
                states[union]=max(states.get(union,0),n+1)
    bounds.append(['joint_monotone',sum(forced),sum(forced&(u[bad]==74)),max(states.values())])
    a=pd.DataFrame(rows,columns='method policy cutoff channel_flights cal_negative_above cal_first fp fp74 exact exact74 tp engines passed'.split())
    b=pd.DataFrame(bounds,columns='method min_fp_keep_all forced74 max_exact_at_7'.split())
    assert len(trace)==52 and (a.fp>=a.fp74).all()
    for key,table in [('summary',a),('bounds',b),('trace',trace)]:
        table.to_csv(r/f'sensor74_{key}.csv',index=False)
    print(a.to_string(index=False),b.to_string(index=False),sep='\n')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        x,d,f=read(sys.argv[1])
        data=measurements(x,d,f)
        study(x,d,f,audit=audit,split=(45,65))
