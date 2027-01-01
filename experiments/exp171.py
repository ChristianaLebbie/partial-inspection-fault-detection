"""171: replay frozen original alerts with causal time-to-failure confirmation."""
from exp170 import study,read,np,pd,r,sys,threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor


def features(x,u):
    parts=[x]
    g=pd.DataFrame(x[:,:3]).groupby(u,sort=False)
    for width in (6,12,24):
        mean=g.transform(lambda a:a.rolling(width,min_periods=1).mean()).to_numpy()
        start=g.shift(width).to_numpy()
        mid=g.shift(width//2).to_numpy()
        parts.extend([mean,np.nan_to_num((x[:,:3]-start)/width),
                      np.nan_to_num((x[:,:3]-2*mid+start)/(width/2))])
    return np.column_stack(parts)


def replay(f,original,protected,scores,dist,pool,spec):
    u=f.unit.to_numpy()
    c=f.cycle.to_numpy()
    life=f.rul.to_numpy()
    urgent=life<=30
    train=u<=45
    cal=(u>45)&(u<=65)
    test=u>65
    bad=test&~urgent
    first=test&protected
    assert (sum(bad),sum(first),sum(test&urgent))==(772,25,775)
    assert (f.groupby('unit').cycle.diff().dropna()==1).all()
    x=np.column_stack([pool,spec,scores['matched'],c%2])
    long=features(x,u)
    prefix=c<=40
    np.testing.assert_allclose(long[prefix],features(x[prefix],u[prefix]))
    rows=[]
    def record(name,flag,cut=np.nan):
        assert not (flag&~original).any()
        for e in np.unique(u[test]):
            k=u==e
            hit=k&urgent&flag
            delay=c[hit].min()-c[k&first].item() if hit.any() else np.nan
            rows.append([name,e,cut,sum(k&bad&flag),sum(hit),sum(k&first&flag),
                         sum(k&urgent&original&~flag),int(hit.any()),delay,
                         sum(k&bad&flag&(life<=45)),sum(k&bad&flag&(life>45))])
    record('original',original)
    details=[]
    for name,X in [('snapshot',x),('history',long)]:
        model=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=12,
                                  max_features=.5,random_state=171,n_jobs=2)
        pred=model.fit(X[train],life[train].clip(max=60)).predict(X)
        assert np.isfinite(pred).all()
        neg=cal&~urgent
        n=sum(neg)//100
        vals=np.sort(pred[neg&original])
        budget=vals[n] if len(vals)>n else np.inf
        keep=np.nextafter(pred[cal&protected].max(),np.inf)
        primary=min(keep,budget)
        assert sum(neg&original&(pred<primary))<=n
        record(name,original&(pred<primary),primary)
        if keep>primary:
            record(name+'_protect',original&(pred<keep),keep)
        # Label-informed threshold bound only, never used to predict.
        false=np.sort(pred[bad&original])
        good=pred[first]
        details.append([name,sum(neg),len(vals),sum(cal&protected),sum(cal&protected&(pred<primary)),
                        sum(false<=good.max()),sum(good<false[7])])
    a=pd.DataFrame(rows,columns='method engine cutoff fp tp kept lost detected delay early_fp distant_fp'.split())
    b=a.groupby('method',sort=False)[['fp','tp','kept','lost','detected','early_fp','distant_fp']].sum()
    assert b.loc['original',['fp','tp','kept']].tolist()==[27,582,25]
    assert (b.tp+b.lost==582).all() and (b.early_fp+b.distant_fp==b.fp).all()
    assert (a.kept==a.delay.eq(0)).all()
    b['fpr']=b.fp/772
    b['sensitivity']=b.tp/775
    b['pass_both']=(b.fp<=7)&(b.kept==25)
    h=pd.DataFrame(details,columns='method cal_neg cal_false_original cal_first cal_kept min_fp_keep_all max_kept_at_7'.split())
    for key,table in [('summary',b.reset_index()),('bounds',h),('engines',a)]:
        table.to_csv(r/f'exp171_{key}.csv',index=False)
    print(b.to_string(),h.to_string(index=False),a[a.engine==74].to_string(index=False),sep='\n')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        study(*read(sys.argv[1]),audit=replay)
