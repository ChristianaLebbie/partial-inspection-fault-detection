"""Retrospective feasibility audit only. No new predictor or tuned policy."""
from exp170 import study,read,np,pd,r,sys,threadpool_limits

def audit(f,original,protected,scores,dist,pool,spec):
    u=f.unit.to_numpy()
    c=f.cycle.to_numpy()
    urgent=f.rul.to_numpy()<=30
    test=u>65
    bad=test&original&~urgent
    first=test&protected
    s=scores['matched']
    cal=(u>45)&(u<=65)
    neg=s[cal&~urgent]
    cut=np.sort(neg)[::-1][len(neg)//100]
    passed=original&(s>cut)
    assert (bad.sum(),first.sum(),sum(bad&passed),sum(first&passed),sum(test&urgent&passed))==(27,25,19,11,554)
    assert np.array_equal(c[bad&passed&(u==74)],np.arange(50,65))
    assert c[first&(u==74)].tolist()==[65]
    trace=f.copy()
    trace['original']=original
    trace['matched_call']=passed
    trace['first']=protected
    trace['match_distance']=dist.mean(axis=1)
    trace['pooled']=pool
    trace['specialist']=spec
    trace['matched_score']=s
    trace.loc[(u==74)&(c>=40)&(c<=66)].to_csv(r/'engine74_trace.csv',index=False)
    print('first score ranges',[(s[m].min(),s[m].max()) for m in (cal&protected,first)])
    print('outside calibration below',sum(first&(s<s[cal&protected].min())))
    # A threshold retaining every original first must accept at least these negatives.
    # Test labels define an optimistic bound only. Never use it to make decisions.
    rows=[]
    evidence={}
    def bound(name,v):
        assert np.isfinite(v[bad|first]).all()
        evidence[name]=v
        forced=bad&(v>=v[first].min())
        rows.append([name,sum(forced&(u==74)),sum(forced&(u!=74)),sum(forced)])
    for name,v in dict(matched=s,pooled=pool,specialist=spec,close_match=-dist.mean(axis=1)).items():
        bound(name,v)
        if name=='close_match':
            continue
        series=pd.Series(v)
        base=series.where(c<=10).groupby(u).transform('mean').to_numpy()
        assert min(c[bad|first])>10
        bound(name+'_relative',v-base)
        for k in (2,6,10):
            bound(name+'_change_'+str(k),series.groupby(u).diff(k).to_numpy())
    for fields in [('matched','pooled_change_2'),('matched','pooled_change_2','specialist_change_2','matched_change_2'),tuple(evidence)]:
        values=np.column_stack([evidence[key] for key in fields])
        forced=(values[bad,None,:]>=values[first][None,:,:]).all(axis=2).any(axis=1)
        print('joint',len(fields),sum(forced),sum(forced&(u[bad]==74)))
        rows.append(['joint_'+str(len(fields)),sum(forced&(u[bad]==74)),sum(forced&(u[bad]!=74)),sum(forced)])
    a=pd.DataFrame(rows,columns=['evidence','forced_74','forced_other','forced_total'])
    print(a.to_string(index=False))
    a.to_csv(r/'engine74_bounds.csv',index=False)
    print('matched above other firsts',sum(bad&(u==74)&(s>s[first&(u!=74)].max())))
    print('outside 74',sum(bad&(u!=74)),sum(first&~passed))

if __name__=='__main__':
    with threadpool_limits(limits=2):
        study(*read(sys.argv[1]),audit=audit)

