"""Experiment 143. Can a causal history veto meet both constraints?
Diagnostic oracle checks are NOT deployable. Reuses Exp142's engine folds."""
from exp142 import np,pd,r,sys,files,Clf,threadpool_limits
from exp139 import policies
def load143(path):
    lim=pd.read_csv(r/'exp135_thresholds.csv').query("method=='learned'").set_index(['seed','target']).threshold
    rows=[]
    totals=[]
    for f in files(path):
        seed,target=f.stem.split('_')
        x=np.load(f)
        cut=lim.loc[int(seed),target]
        old=x[:,4]>0
        g=policies(x,cut)['agreement3']
        y=x[:,2]>0
        for dirty in [False,True]:
            m=(x[:,3]>0)==dirty
            totals.append([int(seed),dirty,(m&~y).sum(),(m&y&~old&g).sum(),(m&~y&~old&g).sum()])
        keys,idx,inv=np.unique(x[:,:2],axis=0,return_index=True,return_inverse=True)
        v=pd.DataFrame({'u':keys[:,0],'cycle':keys[:,1],'alt':x[idx,5],'sub':x[idx,11]})
        h={}
        for n in [3,8,16]:
            for k in ['alt','sub']:
                w=v.groupby('u')[k].rolling(n,min_periods=1)
                for label,z in [('mean',w.mean()),('min',w.min()),('max',w.max())]:
                    h[f'h{n}{k}{label}']=z.to_numpy()[inv.ravel()[old]]
            h[f'h{n}span']=(v.cycle-v.groupby('u').cycle.shift(n)).to_numpy()[inv.ravel()[old]]
        z=x[old]
        rows.append(pd.DataFrame(dict(seed=int(seed),dirty=z[:,3]>0,u=z[:,0].astype(int),truth=z[:,2]>0,
             eligible=(z[:,6]>cut)&(z[:,5]<=0),flag=z[:,6]>cut,raw=z[:,4],alt=z[:,5],sub=z[:,11],
             detector=z[:,6],recent=z[:,7],gap=z[:,8],residual=z[:,9],target=z[:,10],**h)))
    return pd.concat(rows,ignore_index=True),pd.DataFrame(totals,columns=['seed','dirty','n','gain','added']).groupby(['seed','dirty']).sum()

def main(paths):
    groups=['original','repeat','third','new']
    data=[load143(f) for f in paths]
    base=data[0][0]
    ids=np.unique(base.u)
    assert len(ids)==218
    folds=np.array_split(np.random.default_rng(140).permutation(ids),5)
    cols=list(base.columns[6:])
    assert not set(cols)&{'truth','dirty','u','seed','flag','eligible'}
    for d,_ in data:
        d['fold']=-1
        d['risk']=np.nan
        d['drop']=False
    for i,test in enumerate(folds):
        cal=folds[(i+1)%5]
        tr=base[~base.u.isin(np.r_[cal,test])]
        va=base[base.u.isin(cal)&base.truth]
        h=Clf(max_iter=110,max_leaf_nodes=12,min_samples_leaf=80,l2_regularization=8,early_stopping=False,random_state=143).fit(tr[cols],tr.truth)
        low=h.decision_function(va[cols]).min()
        for d,_ in data:
            m=d.u.isin(test)
            risk=h.decision_function(d.loc[m,cols])
            d.loc[m,'fold']=i
            d.loc[m,'risk']=risk
            d.loc[m,'drop']=risk<low
    rows=[]
    for label,(d,t) in zip(groups,data):
        assert d.risk.notna().all()
        for (seed,dirty),s in d.groupby(['seed','dirty']):
            n,gain,added=t.loc[(seed,dirty)]
            neg=~s.truth
            fp=neg.sum()
            budget=int(n)//100
            # Most permissive strict cutoff protecting every observed true decision.
            safe=(s.risk<s.loc[s.truth,'risk'].min()).sum()
            need=max(0,fp+added-budget)
            # Minimum losses under any scalar cutoff on this ordering.
            oracle=0 if need==0 else (s.truth&(s.risk<=s.loc[neg,'risk'].nsmallest(need).max())).sum()
            # For separate fold cutoffs, minimize lost positives for at least j clearances.
            cost=np.r_[0,np.full(need,10**7)]
            foldsafe=0
            for _,part in s.groupby('fold'):
                positive=np.sort(part.loc[part.truth,'risk'].to_numpy())
                negative=np.sort(part.loc[~part.truth,'risk'].to_numpy())
                foldsafe+=np.searchsorted(negative,positive.min() if len(positive) else np.inf)
                prices=np.searchsorted(positive,negative[:need],side='right')
                nxt=cost.copy()
                for j,price in enumerate(prices,1):
                    nxt[j:]=np.minimum(nxt[j:],cost[:-j]+price)
                cost=nxt
            rows.append([label,seed,dirty,n,fp,budget,(neg&s.eligible).sum(),(neg&s.flag).sum(),
                gain,added,need,safe,oracle,foldsafe,cost[-1],(s['drop']&s.truth).sum(),(s['drop']&neg).sum()])
    a=pd.DataFrame(rows,columns='group seed dirty n fp budget eligible_fp flagged_fp recovered added required oracle_safe oracle_loss fold_safe fold_loss lost cleared'.split())
    a['rate']=(a.fp+a.added-a.cleared)/a.n
    a.to_csv(r/'exp143_audit.csv',index=False)
    print(a[a.required>0].to_string(index=False))
    print('passes',sum(a.rate<=.01),'lost',a.lost.sum(),'cleared',a.cleared.sum(),'gained',a.recovered.sum(),'added',a.added.sum())
if __name__=='__main__':
    assert len(sys.argv)==5
    with threadpool_limits(limits=1):
        main(sys.argv[1:])
