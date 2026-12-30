"""156. First-warning and delay audit under pooled temperature confirmation."""
from exp155 import revised,feasible,np,pd,r,sys,CAL,TEST,extract,threadpool_limits,binomtest
models=['pool','quarter','adaptive','thermal']
def run(df,cols):
    v=revised(df,cols)
    # Companion scores are unaffected by the target perturbation.
    # Enumerate flights within clean target histories from observed order.
    v['cycle']=0
    for _,g in v.groupby(['unit','j','target','kind']):
        recorded=df[df.unit==g.unit.iloc[0]]
        flights=recorded if not g.dirty.iloc[0] else recorded[recorded.cycle>10]
        indices=np.tile(flights.cycle.to_numpy(),2 if g.dirty.iloc[0] else 1)
        assert np.array_equal(g.life,np.tile(flights.life.to_numpy(),2 if g.dirty.iloc[0] else 1))
        v.loc[g.index,'cycle']=indices
    clean=v[(~v.dirty)&(v.target=='T30')].copy()
    key=['j','unit','cycle']
    clean=clean.sort_values(key)
    assert not clean.duplicated(key).any()
    for name in models:
        clean[name+'_median']=clean.groupby(['j','unit'])[name].transform(lambda x:x.rolling(3,min_periods=1).median())
    additions=[n+'_median' for n in models]
    v=v.merge(clean[key+additions],on=key,validate='many_to_one',how='left')
    assert v[additions].notna().all().all()
    dev=v[v.unit.isin(CAL)]
    test=v[v.unit.isin(TEST)]
    cuts=[]
    results=[]
    times=[]
    for name in models+additions:
        bounds={}
        for j,block in dev.groupby('j'):
            opts=[feasible(g,name) for _,g in block.groupby('dirty')]
            bounds[j]=max(o[max(o)] for o in opts)
            cuts.append([name,j,bounds[j]])
        for mode in ['global','schedule']:
            lim=max(bounds.values()) if mode=='global' else test.j.map(bounds)
            gate=test[name]>lim
            out=(test.keep|test.extra)&gate
            y=test.life<=30
            near=test.life.between(31,45)
            m=pd.DataFrame(dict(n=~y,positive=y,tp=y&out,fp=~y&out,near=near,near_fp=near&out,
                   first=test['first'],first_lost=test['first']&~out,lost=y&test.keep&~out,
                   recovered=y&~test.keep&out,cleared=~y&test.keep&~out,added=~y&~test.keep&out))
            results.append(m.groupby([test.j,test.dirty,test.unit]).sum().reset_index().assign(method=name,mode=mode))
            intact=test.loc[~test.dirty&y].copy()
            intact['warn']=out.loc[intact.index]
            for (unit,j,target),g in intact.groupby(['unit','j','target']):
                initial=g.loc[g['first'],'cycle']
                if initial.empty: continue
                first=initial.item()
                hits=g.loc[g.warn,'cycle']
                lag=hits.min()-first if len(hits) else np.nan
                times.append([mode,name,unit,j,target,int(first in hits.values),lag])
    pd.DataFrame(cuts,columns=['method','j','cut']).to_csv(r/'exp156_cuts.csv',index=False)
    t=pd.DataFrame(times,columns=['mode','method','unit','j','target','preserved','lag'])
    t.to_csv(r/'exp156_delays.csv',index=False)
    a=pd.concat(results,ignore_index=True)
    a.to_csv(r/'exp156_units.csv',index=False)
    b=a.drop(columns='unit').groupby(['mode','method','j','dirty']).sum().reset_index()
    b['overall']=b.fp/b.n
    b['near_rate']=b.near_fp/b.near
    b['far_rate']=(b.fp-b.near_fp)/(b.n-b.near)
    b['passed']=b[['overall','near_rate','far_rate']].le(.01).all(axis=1)
    b.to_csv(r/'exp156_conditions.csv',index=False)
    print(b.groupby(['mode','method'])[['tp','fp','first_lost','lost','recovered','added','passed']].sum().join(t.groupby(['mode','method']).lag.agg(['median','max','count'])).to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(*extract(sys.argv[1]))

