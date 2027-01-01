"""175 | Causal within-engine risk slopes and RUL quantiles."""
from exp173 import (study, read, np, pd, r, sys, threadpool_limits,
                    make_pipeline, StandardScaler, LogisticRegression)
from sklearn.ensemble import GradientBoostingRegressor


def rates(x,u,c):
    out=np.zeros((len(u),12))
    for e in np.unique(u):
        for phase in (0,1):
            ix=np.flatnonzero((u==e)&(c%2==phase))
            for j,i in enumerate(ix):
                slopes=[]
                for n in (7,13):
                    k=ix[max(0,j+1-n):j+1]
                    t=c[k]-c[k].mean()
                    slopes.append(t@x[k,:3]/max(t@t,1))
                anchor=x[ix[:min(j+1,5)],:3].mean(axis=0)
                out[i]=np.concatenate([*slopes,slopes[0]-slopes[1],x[i,:3]-anchor])
    return out


def replay(f,original,protected,scores,dist,pool,spec):
    u=f.unit.to_numpy()
    c=f.cycle.to_numpy()
    life=f.rul.to_numpy()
    y=life<=30
    train=(u>45)&(u<=55)
    cal=(u>55)&(u<=65)
    test=u>65
    first=protected&test
    neg=cal&~y
    x=np.column_stack([pool,spec,scores['scheduled'],c%2])
    z=rates(x,u,c)
    prefix=c<=40
    np.testing.assert_allclose(z[prefix],rates(x[prefix],u[prefix],c[prefix]))
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
    s=clf.fit(x[train],y[train]).decision_function(x)
    warn=s>np.sort(s[neg])[::-1][sum(neg)//100]
    assert (sum(neg&warn),sum(test&~y&warn),sum(test&y&warn),sum(first&warn))==(5,48,634,25)
    assert (sum(test&~y),sum(test&y),sum(first))==(772,775,25)
    rows=[]
    intervals=[]
    limits=[]
    for design,X in [('current',x),('rates',np.c_[x,z]),('rates_age',np.c_[x,z,c])]:
        q=[]
        for alpha in (.1,.5,.9):
            reg=GradientBoostingRegressor(loss='quantile',alpha=alpha,n_estimators=150,
                learning_rate=.04,max_depth=2,min_samples_leaf=12,random_state=175)
            q.append(reg.fit(X[train],life[train]).predict(X))
        low,mid,high=np.sort(np.stack(q),axis=0)
        assert np.isfinite([low,mid,high]).all()
        for group,k in [('cal',cal),('test',test),('first',first),
                        ('premature',test&warn&~y),('unit74',u==74)]:
            intervals.append([design,group,sum(k),np.mean((low[k]<=life[k])&(life[k]<=high[k])),
                              np.mean(high[k]-low[k]),np.mean(abs(mid[k]-life[k])),
                              np.mean(mid[k]-life[k]),np.mean(z[k,0])])
        for label,p in [('median',mid),('upper',high)]:
            name=design+'_'+label
            cut=p[neg&warn].min()
            flag=warn&(p<cut)
            assert not (flag&neg).any()
            bad=np.sort(p[test&warn&~y])
            good=p[first]
            limits.append([name,cut,sum(bad<=good.max()),sum(good<bad[7])])
            for e in np.unique(u[test]):
                k=u==e
                hit=k&flag&y
                delay=c[hit].min()-c[k&first].item() if hit.any() else np.nan
                rows.append([name,e,sum(k&flag&~y),sum(hit),sum(k&first&flag),int(hit.any()),
                    delay,int(delay<0),int(delay==0),int(delay>0),sum(hit&~original),
                    sum(k&original&y&~flag),sum(k&flag&~y&(life<=45))])
    a=pd.DataFrame(rows,columns='method engine fp tp exact detected delay earlier same later added_tp lost_tp near_fp'.split())
    assert (a.detected==a.earlier+a.same+a.later).all()
    assert (a.exact<=a.earlier+a.same).all()
    assert len(a)==150 and not a.duplicated(['method','engine']).any()
    b=a.groupby('method',sort=False).sum(numeric_only=True).drop(columns=['engine','delay'])
    assert (b.tp==582+b.added_tp-b.lost_tp).all()
    b['fpr']=b.fp/772
    b['recall']=b.tp/775
    b['passed']=(b.fp<=7)&(b.exact==25)
    h=pd.DataFrame(limits,columns='method cutoff min_fp_keep_all max_exact_at_7'.split())
    d=pd.DataFrame(intervals,columns='design group n coverage width median_mae median_bias mean_short_pool_slope'.split())
    for key,table in [('summary',b.reset_index()),('engines',a),('intervals',d),('thresholds',h)]:
        table.to_csv(r/f'exp175_{key}.csv',index=False)
    print(b.to_string(),h.to_string(index=False),d.tail().to_string(index=False),sep='\n')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        study(*read(sys.argv[1]),audit=replay)
