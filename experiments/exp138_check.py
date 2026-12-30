from pathlib import Path
import pandas as pd
from scipy.stats import beta
r=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(r/'exp138_results.csv')
b=pd.read_csv(r/'exp138_timing.csv')
assert len(d)==32 and not d.duplicated(['cohort','condition','method']).any()
for (cohort,condition),g in d.groupby(['cohort','condition']):
    t=g.set_index('method')
    base=t.loc['retain']
    assert (g.tp==base.tp+g.recovered-g.lost).all()
    assert (g.fp==base.fp+g.added-g.cleared).all()
    assert (g.intact_lost<=g.lost).all()
    assert (t.loc[['guard_replace','guard_exclude','frozen137'],['lost','first_lost','cleared']]==0).all().all()
    for act in ['replace','exclude']:
        assert t.loc['guard_'+act,'recovered']==t.loc['flag_'+act,'recovered']
    assert base.engines==(218 if cohort=='complete' else 212)
    if cohort=='prefix': assert base.positives==0
    else:
        q=b[b.condition==condition].sum(numeric_only=True)
        assert (q.negatives,q.original_fp,q.frozen_fp)==(base.negatives,base.fp,t.loc['frozen137','fp'])
    for z in g.itertuples():
        assert abs(z.upper95-beta.ppf(.95,z.probe_fp+1,z.engines-z.probe_fp))<1e-10
    print(cohort,condition,(100*g.fp/g.negatives).round(4).tolist())
