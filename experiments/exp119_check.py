"""Reconcile paired useful visit counts and report timing tradeoffs."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
keys=['batch','schedule','complete','rep']
def prior(prefix,method):
    a=pd.concat([pd.read_csv(r/f'exp118_{prefix}{b}.csv') for b in (103,104)])
    return a[(a.method==method)&(a.compact==0)].set_index(keys).sort_index()
old=pd.concat([pd.read_csv(r/f'exp119_eval_{b}_0.csv') for b in (103,104)])
assert len(old)==1200
for m,a in [('deep',prior('','deep')),('guard',prior('guard_','guard4'))]:
    for suffix,col in [('useful','useful'),('hits','coverage')]:
        pd.testing.assert_series_equal(old.set_index(keys).sort_index()[m+'_'+suffix],a[col],check_names=False)
def audit(a):
    assert not a.duplicated(keys).any()
    assert a.follow_lost.eq(0).all() and a.follow_hits.ge(a.guard_hits).all()
    assert a.follow_useful.ge(a.guard_useful).all() and a.follow_useful.le(a.budget).all()
    assert a.follow_delay.le(5*a.follow_shifted).all()
    deficit=(a.deep_useful-a.guard_useful).clip(lower=0)
    remaining=(a.deep_useful-a.follow_useful).clip(lower=0)
    assert a.filtered_hits.ge(a.deep_hits).all()
    return dict(queues=len(a),filter_deficit=(a.deep_useful-a.filtered_useful).clip(lower=0).sum(),
        filter_lost=a.filtered_lost.sum(),filter_added=(a.filtered_hits-a.deep_hits).sum(),before=deficit.sum(),recovered=(deficit-remaining).sum(),
        remaining=remaining.sum(),deficient_queues=(remaining>0).sum(),lost_hits=a.follow_lost.sum(),
        extra_hits_vs_guard=(a.follow_hits-a.guard_hits).sum(),extra_hits_vs_deep=(a.follow_hits-a.deep_hits).sum(),
        shifted=a.follow_shifted.sum(),delay_cycles=a.follow_delay.sum(),
        all_shift_remaining=(a.deep_all_useful-a.guard_all_useful).clip(lower=0).sum())
assert audit(old)['before']==11
print(audit(old),flush=True)
out={'replay':audit(old)}
for i,name in enumerate(['new_masks','fd004']):
    a=pd.read_csv(r/f'exp119_eval_119_{i}.csv')
    assert len(a)==90 and a.external.eq(i).all()
    out[name]=audit(a)
    print(name,out[name])
pd.DataFrame.from_dict(out,orient='index').to_csv(r/'exp119_summary.csv',index_label='sample')
diag=pd.concat([pd.read_csv(r/f'exp119_diagnostic_{b}.csv') for b in (103,104)])
excluded=diag[diag.positive==0]
assert len(excluded)==11 and not excluded.ever.any()
bad=old[old.guard_useful<old.deep_useful]
assert len(bad.merge(excluded,on=keys,validate='one_to_one'))==11
summary=diag.groupby(['positive','ever']).score.agg(['size','min','max'])
summary.to_csv(r/'exp119_diagnostic_summary.csv')
print('Original deficient queues restored by filter:',(bad.filtered_useful>=bad.deep_useful).sum())
