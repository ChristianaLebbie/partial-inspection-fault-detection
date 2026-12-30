"""Experiment 157. Can a confirmation across all calibrated weights protect earlier alerts?"""
from exp155 import np,pd,r,CAL,TEST,sys,threadpool_limits,extract,revised

def interval(t,c):
    # For each candidate solve (pool - cal_pool) + w*(slope - cal_slope) > 0
    # for every negative candidate. Coincident points fail the strict test.
    a=t.pool.to_numpy()[:,None]-c.pool.to_numpy()
    b=t.slope.to_numpy()[:,None]-c.slope.to_numpy()
    cross=np.divide(-a,b,out=np.zeros_like(a),where=b!=0)
    lower=np.where(b>0,cross,-np.inf).max(1)
    upper=np.where(b<0,cross,np.inf).min(1)
    valid=~((b==0)&(a<=0)).any(1)
    lower[~valid]=np.inf
    return lower,upper

def audit(df,cols):
    v=revised(df,cols)
    v['cycle']=0
    for _,g in v.groupby(['unit','j','target','kind']):
        d=df[df.unit==g.unit.iloc[0]]
        d=d[d.cycle>10] if g.dirty.iloc[0] else d
        ix=np.tile(d.index,2 if g.dirty.iloc[0] else 1)
        assert np.array_equal(df.life.to_numpy()[ix],g.life)
        v.loc[g.index,'cycle']=df.cycle.to_numpy()[ix]
    v['slope']=2*(v.equal-v.pool)
    v['candidate']=v.keep|v.extra
    blocks=[]
    for j,g in v.groupby('j'):
        c=g[g.unit.isin(CAL)&g.candidate&(g.life>30)].drop_duplicates(['pool','slope'])
        t=g[g.unit.isin(TEST)].copy()
        lo,hi=interval(t,c)
        t['lo']=np.where(t.candidate,lo,np.inf)
        t['hi']=hi
        t['routed']=t.candidate&(t.adaptive>c.adaptive.max())
        t['level']=t.candidate&(t.thermal>c.thermal.max())
        for w in [0,.25,.5,.75,1]:
            expected=t.candidate&((t.pool+w*t.slope)>(c.pool+w*c.slope).max())
            assert (( (t.lo<w)&(w<t.hi) )==expected).all()
        blocks.append(t)
    t=pd.concat(blocks,ignore_index=True)
    lo=t.lo.to_numpy()
    hi=t.hi.to_numpy()
    def fixed(w): return (lo<w)&(w<hi)
    any_weight=np.maximum(lo,0)<np.minimum(hi,1)
    rules=dict(pool=fixed(0),quarter=fixed(.25),equal=fixed(.5),specialist=fixed(1),
               endpoints=fixed(0)|fixed(1),adaptive=t.routed.to_numpy(),thermal=t.level.to_numpy(),
               envelope=any_weight,without_additions=any_weight&t.keep.to_numpy())
    # Exhaust all open intervals of fixed-weight decisions. Exact interior
    # breakpoints can only remove warnings, not increase the true count.
    points=np.unique(np.clip(np.r_[0.,1.,lo,hi],0,1))
    grid=np.r_[0.,(points[1:]+points[:-1])/2,points,1.]
    y=t.life.to_numpy()<=30
    near=t.life.between(31,45).to_numpy()
    first=t['first'].to_numpy()
    rows=[]
    for w in np.unique(grid):
        flag=fixed(w)
        rows.append([w,(flag&y).sum(),(flag&~y).sum(),(flag&first).sum()])
    frontier=pd.DataFrame(rows,columns=['weight','tp','fp','first_retained'])
    frontier.to_csv(r/'exp157_fixed.csv',index=False)
    print(len(frontier),frontier[['tp','fp','first_retained']].max())
    print(frontier[frontier.fp==0].nlargest(2,'tp'))
    results=[]
    times=[]
    for name,out in rules.items():
        z=pd.DataFrame(dict(n=~y,positive=y,tp=out&y,fp=out&~y,near=near,near_fp=near&out,
           first=first,first_lost=first&~out,recovered=out&y&~t.keep,lost=t.keep&y&~out,
           added=out&~y&~t.keep,cleared=~out&~y&t.keep))
        results.append(z.groupby([t.j,t.dirty,t.unit]).sum().reset_index().assign(method=name))
        for (u,j,target),g in t[~t.dirty&y].groupby(['unit','j','target']):
            initial=g.loc[g['first'],'cycle']
            if initial.empty: continue
            hits=g.cycle[out[g.index]]
            times.append([name,u,j,target,hits.min()-initial.item(),int(out[g.index[g['first']][0]])])
    d=pd.DataFrame(times,columns=['method','unit','j','target','lag','preserved'])
    d.to_csv(r/'exp157_delays.csv',index=False)
    a=pd.concat(results,ignore_index=True)
    a.to_csv(r/'exp157_units.csv',index=False)
    b=a.drop(columns='unit').groupby(['method','j','dirty']).sum().reset_index()
    b['pass_limit']=(100*b.fp<=b.n)&(100*b.near_fp<=b.near)&(100*(b.fp-b.near_fp)<=b.n-b.near)
    b.to_csv(r/'exp157_conditions.csv',index=False)
    print(b.groupby('method')[['tp','fp','first_lost','lost','added','recovered','pass_limit']].sum().join(d.groupby('method').lag.agg(['median','max','count'])).to_string())
    print(a[a.method.isin(['envelope','quarter','endpoints'])].groupby(['method','unit'])[['tp','fp','first_lost']].sum())
if __name__=='__main__':
    with threadpool_limits(limits=1):audit(*extract(sys.argv[1]))

