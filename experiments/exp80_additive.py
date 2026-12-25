"""Post hoc alarm unions from paired tables. No threshold fitting or raw data."""
from pathlib import Path
from scipy.stats import binomtest
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
p=pd.read_csv(root/'exp80_pairs.csv').query("reference=='exp79'")
base=pd.read_csv(root/'exp80_results.csv').query("model=='exp79'").set_index('scope')
rows=[]
for (candidate,scope),frame in p.groupby(['candidate','scope']):
    z=frame.set_index('metric')
    row=dict(addition=candidate,scope=scope)
    for metric,c in [('early','strictly_before'),('lead6','lead6'),('window','tp'),('false','fp')]:
        a=z.loc[metric]
        assert a.both+a.reference_only==base.at[scope,c]
        row[c]=int(a.both+a.reference_only+a.candidate_only)
        row['extra_'+metric]=int(a.candidate_only)
    row['fpr']=row['fp']/6401
    row['sensitivity']=row['strictly_before']/664
    t=binomtest(row['fp'],6401,alternative='less')
    row['upper95']=t.proportion_ci(.95).high
    row['upper13']=t.proportion_ci(1-.05/13).high
    gain=row['extra_early']
    row['paired_p']=binomtest(gain,gain).pvalue if gain else 1.
    rows.append(row)
d=pd.DataFrame(rows)
assert len(d)==15
union=d.query("scope=='either'").sort_values('paired_p')
d.loc[union.index,'holm5']=np.minimum(1,np.maximum.accumulate(union.paired_p.values*np.arange(5,0,-1)))
d.to_csv(root/'exp80_additive.csv',index=False)
print(d[['addition','scope','strictly_before','lead6','fp','upper13','holm5']].to_string(index=False))
