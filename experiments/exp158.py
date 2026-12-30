"""158. Paired audit of early warning losses and causal history scores."""
from exp153 import limits
from exp151 import *
from scipy.special import logit
methods=['balanced','equal','quarter','simple']
sizes=[100,259,100,248]

def read(folder):
    rows=[]
    for j in range(15):
        for target in ['m7','m12']:
            with np.load(folder/f'{j}_{target}.npz') as a,np.load(folder/f'source_{j}_{target}.npz') as b:
                for k in ['engine','cycle']: assert np.array_equal(a[k],b[k])
                u=a['engine']
                avg=logit(np.clip(a['scores'],1e-10,1-1e-10)).mean(axis=1)
                src=logit(np.clip(b['prob'],1e-10,1-1e-10))
                sm=pd.Series(avg).groupby(u,sort=False).ewm(span=5,adjust=False).mean().droplevel(0)
                assert sm.index.equals(pd.RangeIndex(len(u)))
                lag=pd.Series(src).groupby(u,sort=False).ewm(span=5,adjust=False).mean().to_numpy()
                equal=.5*avg+.5*src
                quarter=.75*avg+.25*src
                stable=b['stable']
                for dirty,kinds in enumerate([[0],[1,2,3]]):
                    counts={k:sum(a[k+str(i)].astype(int) for i in kinds) for k in ['n','keep','add','first','intact']}
                    df=pd.DataFrame(dict(**counts,panel=(u-100000)//10000,life=a['life'],stable=stable,engine=u,
                        cycle=a['cycle'],past=sm.to_numpy(),past_src=lag,equal=equal,quarter=quarter,balanced=np.where(stable,equal,quarter),
                        simple=np.where(stable,equal,avg+.5*(avg-sm.to_numpy()))))
                    rows.append(df.assign(j=j,corrupted=bool(dirty)))
    v=pd.concat(rows,ignore_index=True)
    v['neg']=v.n*(v.life>30)
    v['band']=v.n*v.life.between(31,45)
    return v

v=read(Path(sys.argv[1]))
old=pd.read_csv(r/'exp150_fleets.csv').query("method=='frozen'").set_index(keys).sort_index()
totals=v.groupby(keys)[['neg','band']].sum()
assert np.array_equal(totals,old[['n','near']])
ids=np.sort(v.engine.unique())
assert len(ids)==707
rng=np.random.default_rng(153)
route={}
for p,n in enumerate(sizes,1):
    u=ids[(ids-100000)//10000==p]
    assert len(u)==n
    for i,group in enumerate(np.array_split(rng.permutation(u),5)):
        route.update(dict.fromkeys(group,i))
v['fold']=v.engine.map(route)

w=v[(v.keep+v['add'])>0].copy().reset_index(drop=True)
w['pool']=2*w.quarter-w.equal
w['specialist']=2*w.equal-w.pool
names=['pool','specialist','quarter','equal','balanced']
for fold in range(5):
    dev=w[(w.fold!=fold)&(w.life>30)]
    mask=w.fold==fold
    for name in names:
        limits_j=dev.groupby('j')[name].max()
        w.loc[mask,name+'_margin']=w.loc[mask,name]-w.loc[mask,'j'].map(limits_j)
w['endpoints_margin']=w[['pool_margin','specialist_margin']].max(axis=1)
names=names+['endpoints']
# All warnings require confirmation, including new ones.
def metrics(ok,name,mode):
    y=w.life<=30
    near=w.life.between(31,45)
    out=(w.keep+w['add'])*ok
    z=pd.DataFrame(dict(tp=out*y,fp=out*(~y),near_fp=near*out,first_lost=w['first']*(~ok),lost=w.keep*y*(~ok),
                        recovered=w['add']*y*ok,added=w['add']*(~y)*ok))
    t=z.groupby([w[k] for k in keys]).sum().reindex(old.index,fill_value=0)
    t[['n','near','positive','first']]=old[['n','near','positive','first']]
    t['passed']=(100*t.fp<=t.n)&(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)

    return t.reset_index().assign(method=name,mode=mode)
tables=[metrics(w[n+'_margin']>0,n,'blocked') for n in names]
v['keep']+=v['add']
v['add']=0
v.loc[v.keep>0,[n+'_margin' for n in names]]=w[[n+'_margin' for n in names]].to_numpy()
matches=[]
for key,g in v.groupby(keys):
    opts=[limits(g,n+'_margin') for n in names]
    fp=max(set.intersection(*(set(o) for o in opts)))
    matches.append([*key,fp,*[o[fp] for o in opts]])
cuts=pd.DataFrame(matches,columns=keys+['matched_fp']+names).set_index(keys)
aligned=cuts.reindex(pd.MultiIndex.from_frame(w[keys]))
q=w.quarter_margin>aligned.quarter.to_numpy()
e=w.endpoints_margin>aligned.endpoints.to_numpy()
first=w['first'].astype(bool)
w['trend']=w.quarter-(.75*w.past+.25*w.past_src)
D=(w.pool-w.specialist).abs()
cases=pd.DataFrame(dict(panel=w.panel,change=np.select([q&~e,e&~q],['lost','rescued'],'same'),gap=D,trend=w.trend))
cases[first].groupby(['panel','change']).agg(events=('gap','size'),mean_gap=('gap','mean'),mean_trend=('trend','mean')).to_csv(r/'exp158_diagnosis.csv')
scores=dict(ordered=w.endpoints_margin-.25*(w.pool_margin-w.specialist_margin).abs(),fixed=w.quarter_margin,previous=w.endpoints_margin,
    agreement=.5*(w.endpoints_margin+w.quarter_margin),
    union=np.maximum(w.endpoints_margin,w.quarter_margin),
    recent=w.quarter_margin+.25*w.trend,
    sustained=w.endpoints_margin-.25*w.trend,
    hybrid=np.maximum(w.endpoints_margin-.25*w.trend,w.quarter_margin+.25*w.trend),
    consensus=w.endpoints_margin-.25*D)
summary=[]
groups=w.groupby(keys).indices
results=[]
for name,x in scores.items():
    # Engine-disjoint maximum-negative shift, with no test outcome at prediction.
    # For new raw scores use the same training-only raw transformation per fold.
    rawpool=w.pool
    rawspec=w.specialist
    rawq=w.quarter
    blocked=np.zeros(len(w),bool)
    for fold in range(5):
        dev=w[(w.fold!=fold)&(w.life>30)]
        ref=dev.groupby('j')[['pool','specialist','quarter']].max()
        P=rawpool-w.j.map(ref.pool)
        S=rawspec-w.j.map(ref.specialist)
        Q=rawq-w.j.map(ref.quarter)
        E=np.maximum(P,S)
        z=dict(ordered=E-.25*(P-S).abs(),fixed=Q,previous=E,agreement=.5*(E+Q),union=np.maximum(E,Q),recent=Q+.25*w.trend,
               sustained=E-.25*w.trend,hybrid=np.maximum(E-.25*w.trend,Q+.25*w.trend),consensus=E-.25*D)[name]
        ix=w.fold==fold
        threshold=z.loc[dev.index].groupby(dev.j).max()
        blocked[ix]=(z[ix]>w.j[ix].map(threshold))
    if name=='fixed': assert np.array_equal(blocked,w.quarter_margin>0)
    if name=='previous': assert np.array_equal(blocked,w.endpoints_margin>0)
    # Exact 157 cell budgets. If an indivisible tie prevents an exact match
    # use the highest feasible count below the budget and disclose the shortfall.
    retro=np.zeros(len(w),bool)
    for key,idx in groups.items():
        z=w.iloc[idx]
        neg=z.life>30
        a=z[neg]
        tab=pd.DataFrame(dict(score=x.loc[a.index],near=(a.keep+a['add'])*(a.life<=45),far=(a.keep+a['add'])*(a.life>45)))
        counts=tab.groupby('score').sum().iloc[::-1].cumsum()
        row=old.loc[key]
        over=(counts.sum(axis=1)>cuts.loc[key,'matched_fp'])|(counts.near*100>row.near)|(counts.far*100>row.n-row.near)
        cut=counts.index[over][0] if over.any() else -np.inf
        retro[idx]=x.iloc[idx]>cut
    for mode,flag in [('blocked',blocked),('audit',retro)]:
        t=metrics(flag,name,mode)
        if mode=='audit':
            assert t.passed.all() and (t.fp.to_numpy()<=cuts.matched_fp.to_numpy()).all()
            if name in ['fixed','previous']: assert np.array_equal(flag,q if name=='fixed' else e)
        if name in ('consensus','ordered'):
            for comparator,baseflag in [('fixed',q if mode=='audit' else w.quarter_margin>0),
                                        ('previous',e if mode=='audit' else w.endpoints_margin>0)]:
                for endpoint,weight in [('first',w['first']),('true_calls',(w.keep+w['add'])*(w.life<=30))]:
                    saved=weight*(flag&~baseflag)
                    lost=weight*(~flag&baseflag)
                    delta=(saved-lost).groupby(w.engine).sum().reindex(ids,fill_value=0)
                    draws=np.zeros(10000)
                    for p,num in enumerate(sizes,1):
                        a=delta.to_numpy()[(ids-100000)//10000==p]
                        draws+=rng.choice(a,(10000,num)).sum(axis=1)
                    results.append([name,mode,comparator,endpoint,saved.sum(),lost.sum(),delta.sum(),*np.quantile(draws,[.025,.975])])
            if mode=='audit':
                weights=(w.keep+w['add'])*(w.life<=30)
                print(name,'Previously rescued and still recovered',weights[e&~q&flag].sum(),'of',weights[e&~q].sum())
        t['budget157']=cuts.matched_fp.to_numpy()
        tables.append(t)
        summary.append([name,mode,t.tp.sum(),t.fp.sum(),t.first_lost.sum(),t.passed.sum(),(t.fp==t.budget157).sum(),
             (first&q&~e&flag).sum(),(first&e&~q&flag).sum(),(first&e&q&~flag).sum(),(first&~e&~q&flag).sum()])
out=pd.DataFrame(summary,columns='rule mode tp fp first_lost pass_count exact_count recovered87 retained55 newly_lost_common new_both_missed'.split())
out.to_csv(r/'exp158_summary.csv',index=False)
pd.concat(tables[len(names):]).to_csv(r/'exp158_fleets.csv',index=False)
pairs=pd.DataFrame(results,columns='rule mode comparator endpoint saved lost net lower upper'.split())
pairs.to_csv(r/'exp158_paired.csv',index=False)
print(pairs.to_string(index=False))

