from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'exp73_results.csv')
assert len(d)==156 and not d.duplicated(['dataset','features','policy']).any()
for _,a in d.groupby(['dataset','features']):
    ref=a[a.policy=='fixed3'].iloc[0]
    b=a[a.policy.str.startswith('safe')]
    assert len(b)==3 and (b.channels<=ref.channels).all()
    assert (b.changed==0).all() and (b.lost==0).all()
    assert (b.tp==ref.tp).all() and (b.fp==ref.fp).all()
    assert ref.channels==3*(ref.positives+ref.negatives)
    if ref.dataset.startswith(('valveout','accumulator')):
        assert ref.n90+ref.n100+ref.n115==ref.positives
        assert ref.tp90+ref.tp100+ref.tp115==ref.tp
d['test']=d.dataset.str.replace(r'^valveout\d+$','held_valve',regex=True).str.replace(r'_\d$','',regex=True)
s=d.groupby(['test','features','policy'])[['positives','negatives','tp','fp','channels','tp90','tp100','tp115']].sum()
s['recall']=s.tp/s.positives
s['fpr']=s.fp/s.negatives
s['saved_vs_full']=1-s.channels/(3*(s.positives+s.negatives))
s.to_csv(root/'exp73_summary.csv')
print(s.xs('safe0',level='policy').round(3).to_string())
