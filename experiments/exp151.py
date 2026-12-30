"""Paired early warning audit. No remaining-life input to the confirmation scores."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.special import logit
r=Path(__file__).resolve().parents[1]/'results'
fields='n fp tp positive lost first first_lost near near_fp recovered added cleared intact_lost'.split()
keys=['j','panel','corrupted']

def load(folder):
    rows=[]
    for j in range(15):
        for target in ['m7','m12']:
            with np.load(folder/f'{j}_{target}.npz') as a,np.load(folder/f'source_{j}_{target}.npz') as b:
                for k in ['engine','cycle']: assert np.array_equal(a[k],b[k])
                logits=logit(np.clip(a['scores'],1e-10,1-1e-10))
                source=logit(np.clip(b['prob'],1e-10,1-1e-10))
                avg=logits.mean(axis=1)
                original=a['scores'][np.arange(len(avg)),a['fold']]
                hist=pd.DataFrame({'mix':(avg+source)/2,'pool':avg})
                sm=hist.groupby(a['engine'],sort=False).ewm(span=5,adjust=False).mean().droplevel(0)
                assert sm.index.equals(hist.index)
                for dirty,kinds in enumerate([[0],[1,2,3]]):
                    counts={k:sum(a[k+str(i)].astype(int) for i in kinds) for k in ['n','keep','add','first','intact']}
                    use=(counts['keep']+counts['add'])>0
                    df=pd.DataFrame(dict(**counts,panel=(a['engine']-100000)//10000,life=a['life'],stable=b['stable'],
                        recent=sm.mix.to_numpy(),past=sm.pool.to_numpy(),
                        original=original,fold=a['fold'],pool=avg,source=source,blend=(avg+source)/2,
                        adapt=np.where(b['stable'],source,avg),consensus=avg-.5*logits.std(axis=1)))
                    rows.append(df[use].assign(j=j,corrupted=bool(dirty)))
    v=pd.concat(rows,ignore_index=True)
    assert (v['first']<=v.keep).all()
    return v

def calibrate(v,old,name,budget):
    # One cutoff per observed operating history. Use only schedules 0-9.
    # Allocate false positives to fixed additions first. Learn each cutoff
    # from the fleet groups belonging to that operating regime.
    dev=v[(v.j<10)&(v.life>30)]
    limits=[-np.inf,-np.inf]
    for (j,p,d,near),g in dev.groupby(keys+[dev.life<=45]):
        row=old.loc[(j,p,d)]
        total=row.near if near else row.n-row.near
        allowance=int(total*budget/1000)-g['add'].sum()
        assert allowance>=0
        # Apply the cell cutoff to every regime represented by an original warning.
        w=g[g.keep>0].sort_values(name,ascending=False)
        excess=w[w.keep.cumsum()>allowance]
        if len(excess):
            cut=np.nextafter(excess[name].iloc[0],np.inf)
            for regime in w.stable.unique():
                limits[int(regime)]=max(limits[int(regime)],cut)
    assert np.isfinite(limits).all()
    return limits

def measure(v,old,ok,method):
    true=v.life<=30
    near=v.life.between(31,45)
    lost=v.keep*(~ok)
    out=v.keep*ok+v['add']
    t=pd.DataFrame(dict(fp=out*(~true),tp=out*true,lost=lost*true,first=v['first'],first_lost=v['first']*(~ok),
       near_fp=near*out,recovered=v['add']*true,added=v['add']*(~true),cleared=lost*(~true),
       intact_lost=v.intact*(~ok)*true)).groupby([v[k] for k in keys]).sum().reindex(old.index,fill_value=0)
    t[['n','positive','near']]=old[['n','positive','near']]
    t['overall']=t.fp/t.n
    t['near_rate']=t.near_fp/t.near
    t['far_rate']=(t.fp-t.near_fp)/(t.n-t.near)
    t['passed']=t[['overall','near_rate','far_rate']].max(axis=1)<=.01
    return t.assign(method=method).reset_index()

def main(folder):
    old=pd.read_csv(r/'exp150_fleets.csv').query("method=='frozen'").set_index(keys).sort_index()
    v=load(folder)
    cuts=pd.read_csv(r/'exp149_followup_thresholds.csv').query("method=='budget006'").groupby('fold').cutoff.max().to_numpy()
    base=measure(v,old,v.original>=cuts[v.fold],'frozen')
    assert np.array_equal(base.set_index(keys)[fields],old[fields])
    tables=[base]
    logs=[]
    for name in ['original','pool','source','adapt','blend','consensus']:
        for budget in [6,8,10]:
            limits=calibrate(v,old,name,budget)
            method=f'{name}_{budget}'
            t=measure(v,old,v[name]>=np.where(v.stable,limits[1],limits[0]),method)
            assert t[t.j<10].passed.all()
            tables.append(t)
            logs.append([method,*limits])
    pd.DataFrame(logs,columns=['method','variable_or_short','stable']).to_csv(r/'exp151_cuts.csv',index=False)
    a=pd.concat(tables,ignore_index=True)
    a.to_csv(r/'exp151_fleets.csv',index=False)
    summary=[]
    for method,g in a.groupby('method'):
        d=dict(method=method)
        for title,t in [('dev',g[g.j<10]),('check',g[g.j>=10]),('all',g)]:
            for k in ['first_lost','lost','fp','passed','tp']:
                d[title+'_'+k]=t[k].sum()
            d[title+'_fd3']=t[t.panel==3].first_lost.sum()
            d[title+'_max']=t.near_rate.max()
        summary.append(d)
    s=pd.DataFrame(summary)
    # Rank within the primary budget before looking at check scores.
    winner=s[s.method.str.endswith('_8')].sort_values(['dev_first_lost','dev_fd3','dev_lost','method']).iloc[0].method
    s['primary']=s.method==winner
    s.to_csv(r/'exp151_summary.csv',index=False)
    print('primary',winner)
    print(s[['method','dev_first_lost','check_first_lost','all_first_lost','all_fd3','all_lost','all_fp','all_passed','all_max']].to_string(index=False))

if __name__=='__main__':
    main(Path(sys.argv[1]))

