"""173 | Bidirectional decisions from continuous scheduled evidence."""
from exp171 import study, read, np, pd, r, sys, threadpool_limits, features
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def replay(f, original, protected, scores, dist, pool, spec):
    u=f.unit.to_numpy()
    c=f.cycle.to_numpy()
    y=f.rul.to_numpy()<=30
    fit=(u>45)&(u<=55)
    cal=(u>55)&(u<=65)
    test=u>65
    neg=cal&~y
    first=test&protected
    assert (sum(test&~y),sum(test&y),sum(first))==(772,775,25)
    assert (sum(test&original&~y),sum(test&original&y))==(27,582)
    assert np.array_equal(np.unique(u[first]),np.arange(66,91))
    x=np.column_stack([pool,spec,scores['scheduled'],c%2])
    history=features(x,u)
    prefix=c<=40
    np.testing.assert_allclose(history[prefix],features(x[prefix],u[prefix]))
    rows=[]
    bounds=[]
    def record(name,flag):
        for e in np.unique(u[test]):
            k=u==e
            hit=k&y&flag
            start=c[k&first].item()
            delay=c[hit].min()-start if hit.any() else np.nan
            rows.append([name,e,start,sum(k&~y),sum(k&y),sum(k&~y&flag),sum(hit),
                         sum(k&first&flag),int(hit.any()),delay,int(delay<0),int(delay==0),
                         int(delay>0),sum(hit&~original),sum(k&y&original&~flag),
                         sum(k&~y&flag&~original),sum(k&~y&original&~flag)])
    record('original',original)
    for name,X in [('current',x),('history',history)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
        model.fit(X[fit],y[fit])
        score=model.decision_function(X)
        assert np.isfinite(score).all()
        budget=sum(neg)//100
        cut=np.sort(score[neg])[::-1][budget]
        flag=score>cut
        assert sum(flag&neg)<=budget
        record(name,flag)
        # Test labels enter these diagnostic bounds only after decisions are fixed.
        bad=np.sort(score[test&~y])[::-1]
        good=score[first]
        bounds.append([name,sum(fit),sum(neg),budget,cut,sum(flag&neg),
                       sum(bad>=good.min()),sum(good>bad[7])])
    a=pd.DataFrame(rows,columns='method engine baseline_first negatives positives fp tp exact detected delay earlier same later added_tp lost_tp added_fp removed_fp'.split())
    assert not a.duplicated(['method','engine']).any()
    assert (a.earlier+a.same+a.later==a.detected).all()
    assert (a.exact<=a.earlier+a.same).all()
    b=a.groupby('method',sort=False).sum(numeric_only=True).drop(columns=['engine','baseline_first','delay'])
    assert (b.tp==582+b.added_tp-b.lost_tp).all()
    assert (b.fp==27+b.added_fp-b.removed_fp).all()
    b['fpr']=b.fp/b.negatives
    b['recall']=b.tp/b.positives
    b['passed']=(b.fp<=7)&(b.exact==25)
    h=pd.DataFrame(bounds,columns='method fit_rows cal_neg budget cutoff cal_fp min_fp_keep_all max_exact_at_7'.split())
    for name,table in [('summary',b.reset_index()),('engines',a),('calibration',h)]:
        table.to_csv(r/f'exp173_{name}.csv',index=False)
    print(b.to_string(),h.to_string(index=False),a[a.engine==74].to_string(index=False),sep='\n')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        study(*read(sys.argv[1]),audit=replay)
