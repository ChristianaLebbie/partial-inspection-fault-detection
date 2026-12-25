"""Replay the primary decision and compare pooled and residual thresholds."""
from exp59_fixed import np,pd,root,load_ai4i,random_mix,apply_schedule,StratifiedGroupKFold,hidden_mask,visible_mask,average_precision_score
from pfi.schedules import round_robin
base=root/'results'
pred=base/'predictions'
d=load_ai4i()
results=pd.read_csv(base/'exp69_metrics.csv')
records=[]
for k in range(5):
    ds=f'FD00{k}' if k else 'AI4I'
    for schedule,fn in [('random',random_mix),('rotating',round_robin)]:
        for seed in ([6410] if k else range(6900,6905)):
            stem=f'exp64_{ds}_{schedule}' if k else f'exp69_base_{schedule}_{seed}'
            with np.load(pred/(stem+'.npz')) as z:
                y,p,u=z['y'],z['scores'],z['unit']
                if k:
                    folds=np.zeros(len(y),int)
                    norm=[z['normal']]
                else:
                    assert np.array_equal(d.y,y) and np.array_equal(d.unit,u)
                    folds=z['fold']
                    norm=[z[f'normal{i}'] for i in range(5)]
                    schedule_labels=fn(d,seed+100)
                    assert np.array_equal(hidden_mask(d,schedule_labels),z['hidden'])
                    assert np.array_equal(visible_mask(d,schedule_labels),z['visible'])
                    t=pd.read_csv(base/(stem+'.csv'))
                    assert list(t.method)==list(z['methods'])
                    for j in range(7):
                        np.testing.assert_allclose(average_precision_score(y,p[:,j]),t.PR_AUC.iloc[j],atol=1e-12,rtol=0)
                    for fold,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,u)):
                        a,b=next(StratifiedGroupKFold(4,shuffle=True,random_state=seed+1).split(tr,y[tr],u[tr]))
                        assert (folds[te]==fold).all() and len(norm[fold])==(y[tr[b]]==0).sum()
                        assert not set(u[tr[a]])&set(u[tr[b]]) and not set(u[tr])&set(u[te])
            with np.load(pred/f'exp69_decisions_{ds}_{schedule}_{seed}.npz') as saved:
                first=saved['first']
                candidate=saved['learned']
                for m in saved.files:
                    assert np.all(~first|saved[m])
            for fold,c in enumerate(norm):
                ix=folds==fold
                cut=np.sort(c[:,0])[int(np.ceil(.993*(len(c)-1)))]
                assert np.array_equal(first[ix],p[ix,0]>cut)
                keep=c[:,0]<=cut
                q=(8*len(c))//1000-np.count_nonzero(~keep)
                assert q>=0
                pool=np.partition(c[:,4],len(c)-1-q)[-1-q]
                residual=np.partition(c[keep,4],keep.sum()-1-q)[-1-q]
                assert residual<=pool
                old=first[ix]|(p[ix,4]>pool)
                now=first[ix]|(p[ix,4]>residual)
                assert np.array_equal(now,candidate[ix]) and np.all(~old|now)
                extra=now&~old
                records.append([ds,schedule,seed,fold,q,pool,residual,int((extra&(y[ix]==1)).sum()),int((extra&(y[ix]==0)).sum())])
            row=results[(results.domain==ds)&(results.schedule==schedule)&(results.seed==seed)&(results.method=='learned')].iloc[0]
            assert row.added_tp==np.sum((candidate&~first)&(y==1)) and row.false_alarms==np.sum(candidate&(y==0))
out=pd.DataFrame(records,columns='domain schedule seed fold quota pooled_cut residual_cut extra_tp extra_fp'.split())
assert len(out)==58
out.to_csv(base/'exp69_ablation.csv',index=False)
print('Verified',len(out),'splits, lower thresholds:',(out.residual_cut<out.pooled_cut).sum())
print(out.groupby(['domain','schedule'])[['extra_tp','extra_fp']].sum())
