"""153. Separate retrospective exact matching from engine-blocked calibration."""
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
                equal=.5*avg+.5*src
                quarter=.75*avg+.25*src
                stable=b['stable']
                for dirty,kinds in enumerate([[0],[1,2,3]]):
                    counts={k:sum(a[k+str(i)].astype(int) for i in kinds) for k in ['n','keep','add','first','intact']}
                    df=pd.DataFrame(dict(**counts,panel=(u-100000)//10000,life=a['life'],stable=stable,engine=u,
                        equal=equal,quarter=quarter,balanced=np.where(stable,equal,quarter),
                        simple=np.where(stable,equal,avg+.5*(avg-sm.to_numpy()))))
                    rows.append(df.assign(j=j,corrupted=bool(dirty)))
    v=pd.concat(rows,ignore_index=True)
    v['neg']=v.n*(v.life>30)
    v['band']=v.n*v.life.between(31,45)
    return v

def limits(g,name):
    # Ties stay together. Threshold strictly above the next negative score.
    neg=g[g.life>30]
    near=neg.life<=45
    cap=[neg.loc[near,'n'].sum()//100,neg.loc[~near,'n'].sum()//100]
    extra=[neg.loc[near,'add'].sum(),neg.loc[~near,'add'].sum()]
    assert min(np.subtract(cap,extra))>=0
    z=neg[neg.keep>0]
    tab=pd.DataFrame({'score':z[name],'near':z.keep*(z.life<=45),'far':z.keep*(z.life>45)})
    t=tab.groupby('score',sort=True).sum().iloc[::-1]
    out={}
    a,b=extra
    for score,x,y in t.itertuples():
        out[a+b]=score
        a+=x
        b+=y
        if a>cap[0] or b>cap[1]: break
    else: out[a+b]=-np.inf
    return out

def run(folder):
    v=read(folder)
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
    cells=[]
    for key,g in v.groupby(keys):
        options=[limits(g,name) for name in methods]
        common=set.intersection(*(set(t) for t in options))
        fp=max(common)
        cells.append([*key,fp,len(common),*[t[fp] for t in options]])
    cuts=pd.DataFrame(cells,columns=keys+['matched_fp','choices']+methods).set_index(keys)
    cuts.to_csv(r/'exp153_matching.csv')
    w=v[(v.keep+v['add'])>0].copy().reset_index(drop=True)
    ix=pd.MultiIndex.from_frame(w[keys])
    matched=cuts.reindex(ix)
    tables=[]
    pairs=[]
    for mode in ['matched','blocked','buffer8','buffer6','buffer4']:
        ok={}
        for name in methods:
            if mode=='matched':
                flag=w[name]>matched[name].to_numpy()
            else:
                flag=pd.Series(False,index=w.index)
                for fold in range(5):
                    # Exclude every replay of each validation engine.
                    train=v[(v.fold!=fold)&(v.j<10)]
                    den=train.groupby(keys)[['neg','band']].sum().rename(columns={'neg':'n','band':'near'})
                    eligible=w[(w.fold!=fold)&(w.j<10)]
                    lo,hi=calibrate(eligible,den,name,10 if mode=='blocked' else int(mode[-1]))
                    test=w.fold==fold
                    flag[test]=w.loc[test,name]>=np.where(w.loc[test,'stable'],hi,lo)
            ok[name]=flag
            t=measure(w,old,flag,name).assign(mode=mode)
            if mode=='matched':
                assert np.array_equal(t.fp,cuts.matched_fp) and t.passed.all()
            tables.append(t)
            print(mode,name,t.passed.sum(),t[['first_lost','lost','fp','tp']].sum().tolist(),t.near_rate.max(),t.groupby('panel').first_lost.sum().tolist(),flush=True)
        if mode.startswith('buffer'): continue
        for name in methods[1:]:
            for endpoint,weights in [('first',w['first']),('urgent',w.keep*(w.life<=30))]:
                saved=weights*(ok['balanced']&~ok[name])
                harmed=weights*(~ok['balanced']&ok[name])
                delta=(saved-harmed).groupby(w.engine).sum().reindex(ids,fill_value=0)
                sample=np.zeros(10000)
                for p,n in enumerate(sizes,1):
                    d=delta.to_numpy()[(ids-100000)//10000==p]
                    sample+=rng.choice(d,(10000,n)).sum(axis=1)
                pairs.append([mode,name,endpoint,saved.sum(),harmed.sum(),delta.sum(),*np.quantile(sample,[.025,.975])])
    pd.concat(tables).to_csv(r/'exp153_fleets.csv',index=False)
    out=pd.DataFrame(pairs,columns='mode control endpoint saved harmed net lower upper'.split())
    out.to_csv(r/'exp153_paired.csv',index=False)
    print(out.to_string(index=False))
if __name__=='__main__':
    run(Path(sys.argv[1]))

