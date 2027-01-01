"""172 | Leave each calibration engine out of the reference maxima."""
from exp171 import study,read,np,pd,r,sys,threadpool_limits,features,ExtraTreesRegressor

rows=[]
checks=[]


def evaluate(f,original,protected,scores,dist,pool,spec,proto):
    u=f.unit.to_numpy()
    c=f.cycle.to_numpy()
    life=f.rul.to_numpy()
    y=life<=30
    train=u<=fit_end
    cal=(u>fit_end)&(u<=cal_end)
    test=u>cal_end
    assert np.all(train.astype(int)+cal+test==1)
    for e in np.unique(u[cal]):
        ref=cal&(u!=e)&~y
        mask=u==e
        np.testing.assert_array_equal(proto[mask],(pool[mask]>pool[ref].max())|(spec[mask]>spec[ref].max()))
    X=features(np.column_stack([pool,spec,scores['matched'],c%2]),u)
    pred=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=12,max_features=.5,
                             random_state=171,n_jobs=2).fit(X[train],life[train].clip(max=60)).predict(X)
    assert np.isfinite(pred).all()

    def record(method,call):
        assert np.all(call<=original)
        for e in np.unique(u[test]):
            k=u==e
            hit=k&y&call
            first=k&protected
            delay=c[hit].min()-c[first].item() if hit.any() else np.nan
            rows.append([label,method,e,sum(k&~y),sum(k&y),sum(k&~y&call),sum(hit),
                         int(first.any()),sum(first&call),int(hit.any()),delay,sum(k&call&(c<=10))])

    record('original',original)
    neg=cal&~y
    budget=sum(neg)//100
    for name,a in [('same',original),('excluded',proto)]:
        first=cal&a&y
        first&=pd.Series(first).groupby(u).cumsum().to_numpy()==1
        bad=neg&a
        vals=np.sort(pred[bad])
        cap=vals[budget] if len(vals)>budget else np.inf
        cut=min(cap,np.nextafter(pred[first].max(),np.inf))
        accept=pred<cut
        assert sum(accept&bad)<=budget
        checks.append([label,name,sum(neg),budget,sum(bad),len(np.unique(u[bad])),sum(first),
                       sum(accept&bad),sum(accept&first),cut])
        record(name,original&accept)


if __name__=='__main__':
    x,d,f=read(sys.argv[1])
    with threadpool_limits(limits=2):
        for label,fit_end,cal_end,end in [('DS08',45,65,90),('DS06_07',25,45,65)]:
            study(x[d.unit<=end],d[d.unit<=end],f[f.unit<=end],audit=evaluate,split=(fit_end,cal_end))
    a=pd.DataFrame(rows,columns='split method engine negatives positives fp tp available kept detected delay early_calls'.split())
    h=pd.DataFrame(checks,columns='split method negatives budget candidates engines first accepted_fp accepted_first cutoff'.split())
    assert (a.kept==a.delay.eq(0)).all() and not a.duplicated(['split','method','engine']).any()
    b=a.groupby(['split','method'],sort=False).sum(numeric_only=True).drop(columns=['engine','delay'])
    b['engines']=a.groupby(['split','method']).size()
    b['fpr']=b.fp/b.negatives
    b['recall']=b.tp/b.positives
    b['passed']=(100*b.fp<=b.negatives)&(b.kept==b.engines)
    assert b.loc[('DS08','same'),['fp','tp','kept']].tolist()==[18,551,11]
    assert b.loc[('DS08','original'),['fp','tp','kept']].tolist()==[27,582,25]
    for name,df in [('engines',a),('calibration',h),('summary',b.reset_index())]:
        df.to_csv(r/f'exp172_{name}.csv',index=False)
    print(h.to_string(index=False),b.to_string(),sep='\n')
