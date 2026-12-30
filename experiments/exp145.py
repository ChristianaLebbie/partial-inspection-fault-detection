"""Evaluate frozen selective policies and a separate outcome-aware feasibility bound."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
r=Path(__file__).resolve().parents[1]/'results'

def frontier(d):
    # For each false alarm, a downward-closed rejection region containing
    # this point must also contain every positive below it in both coordinates.
    pos=d[d.truth].sort_values('h')
    neg=d[~d.truth]
    loc=np.searchsorted(pos.h.to_numpy(),neg.h.to_numpy(),side='right')
    minima=np.r_[np.inf,np.minimum.accumulate(pos.a.to_numpy())]
    return int((neg.a.to_numpy()<minima[loc]).sum())

def run(folder):
    tables=[]
    bounds=[]
    ref=pd.read_csv(r/'exp144_calibration.csv')
    joint=pd.read_csv(r/'exp145_calibration.csv').set_index('fold').joint_cut
    for label in ['original','repeat','third','new','fresh']:
        d=pd.read_csv(folder/f'{label}.csv')
        counts=pd.read_csv(folder/f'{label}_counts.csv').set_index(['seed','dirty'])
        d['h']=np.load(folder/f'history_{label}.npy')
        d['a']=np.load(folder/f'acquire_{label}.npy')
        assert d.u.nunique()==218 and d.groupby('u').fold.nunique().max()==1
        def cut(e,m):
            return d.fold.map(ref[ref.evidence==e].set_index('fold')[m+'_cut'])
        h=d.h
        a=d.a
        j=d.fold.map(joint)
        assert j.le(0).all()
        never=h<-np.inf
        always=~never
        # Each buy decision uses only existing readings. Scores for hypothetical
        # non-purchases are available offline for comparison but never used to cancel.
        methods={'keep':(never,never),'select':(h<0,(h<j)&(a<j)),
                 'select_lean':(h<j,a<j),
                 'double_protect':(h<cut('history','protect'),a<cut('acquire','protect')),
                 'screen_budget':(h<0,a<cut('acquire','budget')),
                 'double_budget':(h<cut('history','budget'),a<cut('acquire','budget'))}
        for mode in ['protect','budget']:
            methods['all_'+mode]=(always,a<cut('acquire',mode))
            methods['history_'+mode]=(never,h<cut('history',mode))
        for (seed,dirty),v in d.groupby(['seed','dirty']):
            n,gain,added=counts.loc[seed,dirty]
            fp=(~v.truth).sum()
            need=max(0,fp+added-int(n)//100)
            safe=sum(frontier(g) for _,g in v.groupby('fold'))
            bounds.append([label,seed,dirty,need,safe,max(0,need-safe)])
            for method,(buy,reject) in methods.items():
                acquire=buy.loc[v.index]
                drop=reject.loc[v.index]
                if not method.startswith('history_'): drop=drop&acquire
                lost=drop&v.truth
                cleared=(drop&~v.truth).sum()
                tables.append([label,seed,dirty,method,n,fp,gain,added,len(v),acquire.sum(),cleared,lost.sum(),
                               (lost&v.intact).sum(),v['first'].sum(),(lost&v['first']).sum(),(fp+added-cleared)/n])
    t=pd.DataFrame(tables,columns='group seed dirty method n fp recovered added alarms purchases cleared lost intact_lost first first_lost rate'.split())
    b=pd.DataFrame(bounds,columns='group seed dirty required oracle_max_safe shortfall'.split())
    t.to_csv(r/'exp145_results.csv',index=False)
    b.to_csv(r/'exp145_feasibility.csv',index=False)
    print(b[b.required>0].to_string(index=False))
    print(t.assign(passed=t.rate<=.01).groupby('method').agg({'passed':'sum','rate':'max','purchases':'sum','cleared':'sum','lost':'sum','intact_lost':'sum','first_lost':'sum'}).to_string())
if __name__=='__main__':
    run(Path(sys.argv[1]))

