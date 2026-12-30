from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp141_schedule.csv')
b=pd.read_csv(r/'exp140_schedules.csv').query("method=='guard'")
assert len(a)==90
for row in b.itertuples():
    z=a[(a.schedule==row.group+'_'+str(row.seed))&(a.dirty==(row.sample=='corrupted'))&(a.method=='guard')].iloc[0]
    assert all(z[k]==getattr(row,k) for k in ['tp','fp','first','first_lost','lost','positive','negative'])
for _,g in a.groupby(['schedule','dirty']):
    assert (g.tp+g.lost-g.recovered).nunique()==1
d=pd.read_csv(r/'exp141_disagreements.csv').groupby(['action','change']).sum(numeric_only=True)
for z in pd.read_csv(r/'exp141_direction.csv').itertuples():
    q=d.loc[z.action]
    np.testing.assert_allclose(q.corrections/q.n,[z.add_fraction,z.withdrawal_fraction])
    assert z.lower<z.difference<z.upper
print('Verified schedule totals against Experiment 140 and checked direction counts.')
