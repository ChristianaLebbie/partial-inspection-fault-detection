"""Check paired accounting and the preselected development rule."""
from exp151 import *
a=pd.read_csv(r/'exp151_fleets.csv')
h=pd.read_csv(r/'exp151_history.csv')
s=pd.read_csv(r/'exp151_summary.csv')
winner=s[s.method.str.endswith('_8')].sort_values(['dev_first_lost','dev_fd3','dev_lost','method']).iloc[0].method
assert winner=='blend_8' and s[s.primary].method.tolist()==[winner]
ref=pd.read_csv(r/'exp150_fleets.csv').query("method=='retain'").set_index(keys).sort_index()
assert len(a)==19*120 and len(h)==12*120
for name,t in pd.concat([a,h]).groupby('method'):
    t=t.set_index(keys).sort_index()
    assert t.index.equals(ref.index)
    for col in ['n','positive','near','first']: assert (t[col]==ref[col]).all()
    assert (t.tp==ref.tp+t.recovered-t.lost).all()
    assert (t.fp==ref.fp+t.added-t.cleared).all()
    assert (t.first_lost<=t.lost).all() and (t.first_lost<=t['first']).all()
    passed=(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)&(100*t.fp<=t.n)
    assert (passed==t.passed).all()
    if name==winner: assert passed.all()
    if name in [winner,'frozen','blend_10','blend_-0.5_10']:
        print(name,t[['overall','near_rate','far_rate']].max().tolist(),t[fields].sum().to_dict())
        print(t.reset_index().query('j>=10').groupby('panel').first_lost.sum().tolist())
print('All 31 rules verified.')
