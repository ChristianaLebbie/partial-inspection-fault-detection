"""174 | Separate advisory retention from urgent maintenance escalation."""
from exp173 import (study, read, np, pd, r, sys, threadpool_limits, features,
                    make_pipeline, StandardScaler, LogisticRegression)


def replay(f,original,protected,scores,dist,pool,spec):
    u=f.unit.to_numpy()
    c=f.cycle.to_numpy()
    life=f.rul.to_numpy()
    urgent=life<=30
    early=(life>30)&(life<=45)
    train=(u>45)&(u<=55)
    cal=(u>55)&(u<=65)
    test=u>65
    neg=cal&~urgent
    first=test&protected
    assert (sum(test&~urgent),sum(test&urgent),sum(first))==(772,775,25)
    x=np.column_stack([pool,spec,scores['scheduled'],c%2])

    def risk(X,k):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
        model.fit(X[k],urgent[k])
        s=model.decision_function(X)
        assert np.isfinite(s).all()
        return s

    base=risk(x,train)
    edge=risk(features(x,u),train&(life<=45))
    cutoff=np.sort(base[neg])[::-1][sum(neg)//100]
    warn=base>cutoff
    assert (sum(warn&neg),sum(test&warn&~urgent),sum(test&warn&urgent),sum(first&warn))==(5,48,634,25)
    rows=[]
    thresholds=[]

    def record(name,any_call,alarm):
        advisory=any_call&~alarm
        assert (alarm<=any_call).all()
        for e in np.unique(u[test]):
            k=u==e
            ref=k&first
            start=c[ref].item()
            hit=k&alarm&urgent
            delay=c[hit].min()-start if hit.any() else np.nan
            rows.append([name,e,sum(k&alarm&~urgent),sum(hit),sum(ref&alarm),
                         sum(ref&advisory),sum(ref&any_call),int(hit.any()),delay,
                         int(delay<0),int(delay==0),int(delay>0),sum(k&advisory&urgent),
                         sum(k&advisory&early),sum(k&advisory&(life>45)),
                         sum(k&alarm&early),sum(k&alarm&(life>45)),
                         sum(hit&~original),sum(k&original&urgent&~alarm)])

    record('original',original,original)
    record('173_current',warn,warn)
    for name,s,budget in [('boundary_strict',edge,0),('base_strict',base,0),
                          ('boundary_budget',edge,sum(neg)//100)]:
        bad=np.sort(s[neg&warn])[::-1]
        cut=bad[budget] if budget<len(bad) else -np.inf
        alarm=warn&(s>cut)
        assert sum(alarm&neg)<=budget
        record(name,warn,alarm)
        # Retrospective feasibility only. All original firsts are candidates.
        b=np.sort(s[test&warn&~urgent])[::-1]
        good=s[first]
        thresholds.append([name,cutoff,cut,sum(neg),len(bad),sum(neg&alarm),
                           sum(b>=good.min()),sum(good>b[7])])
    a=pd.DataFrame(rows,columns=('method engine fp tp exact advisory_first any_first detected delay '
        'earlier same later adv_urgent adv_early adv_distant fp_early fp_distant added_tp lost_tp').split())
    assert (a.detected==a.earlier+a.same+a.later).all()
    assert (a.exact+a.advisory_first==a.any_first).all()
    assert (a.fp==a.fp_early+a.fp_distant).all()
    assert not a.duplicated(['method','engine']).any()
    b=a.groupby('method',sort=False).sum(numeric_only=True).drop(columns=['engine','delay'])
    assert (b.tp==582+b.added_tp-b.lost_tp).all()
    assert (b.any_first==25).all()
    z=b.iloc[1:]
    assert (z.tp+z.adv_urgent==634).all()
    assert (z.fp+z.adv_early+z.adv_distant==48).all()
    b['fpr']=b.fp/772
    b['recall']=b.tp/775
    b['passed']=(b.fp<=7)&(b.exact==25)
    h=pd.DataFrame(thresholds,columns='method candidate_cut escalation_cut cal_neg candidates cal_fp min_fp_keep_all max_exact_at_7'.split())
    for name,df in [('engines',a),('summary',b.reset_index()),('thresholds',h)]:
        df.to_csv(r/f'exp174_{name}.csv',index=False)
    print(b.to_string(),h.to_string(index=False),sep='\n')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        study(*read(sys.argv[1]),audit=replay)
