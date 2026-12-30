from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
t=pd.read_csv(r/'exp142_rates.csv')
p=pd.read_csv(r/'exp142_pairs.csv')
c=pd.read_csv(r/'exp142_calibration.csv')
b=pd.read_csv(r/'exp140_schedules.csv').query("method=='original'").set_index(['group','seed','sample'])
assert len(t)==120 and len(p)==4 and len(c)==30
for (label,seed,dirty),v in t.groupby(['replay','seed','dirty']):
    a=v.set_index('method')
    z=a.loc['retain']
    assert len(a)==5 and a.index.is_unique
    assert (a.tp==z.tp+a.rescued-a.lost).all()
    assert (a.fp==z.fp+a.added-a.cleared).all()
    assert (a.lost>=a.intact_lost).all() and (a.first_lost<=a.lost).all()
    assert a.loc['protected','lost']==0 and a.loc['protected','cleared']==0
    if label!='new':
        ref=b.loc[{'original':'complete','repeat':'new_schedule','third':'fresh_schedule'}[label],seed,'corrupted' if dirty else 'clean']
        assert (ref.tp,ref.fp,ref.positive,ref.negative)==(z.tp,z.fp,z.positives,z.negatives)
q=t.query("replay=='new'").groupby('method').sum(numeric_only=True)
err=q.positives-q.tp+q.fp
for row in p.itertuples():
    assert err[row.control]-err.asymmetric==row.errors_avoided
assert q.loc['asymmetric','cleared']==q.loc['asymmetric','lost']==0
print('Passed. Infeasible calibration strata:',(c.needed>c.available).sum())
print(c[c.needed>c.available])
