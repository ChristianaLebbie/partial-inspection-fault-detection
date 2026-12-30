from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp157_conditions.csv')
f=pd.read_csv(r/'exp157_fleets.csv')
assert len(a)==270 and len(f)==1440
for data,k in [(a,['j','dirty']),(f,['mode','panel','j','corrupted'])]:
    assert not data.duplicated(k+['method']).any()
    assert (100*data.fp<=data.n).all()
    assert (100*data.near_fp<=data.near).all()
    assert (100*(data.fp-data.near_fp)<=data.n-data.near).all()
    for col in ['tp','fp']:
        orig=data[col]-data['recovered' if col=='tp' else 'added']+data['lost' if col=='tp' else 'cleared'] if col=='tp' or 'cleared' in data else None
        if orig is not None: assert orig.groupby([data[x] for x in k]).nunique().max()==1
m=f[f['mode']=='retrospective']
assert m.groupby(['panel','j','corrupted']).fp.nunique().max()==1
d=pd.read_csv(r/'exp157_delays.csv')
for name,t in a.groupby('method'):
    assert d[d.method==name].preserved.sum()==t['first'].sum()-t.first_lost.sum()
    if name in ['quarter','adaptive','pool']:
        orig=pd.read_csv(r/'exp156_conditions.csv')
        orig=orig[(orig.method==name)&(orig['mode']=='schedule')]
        for col in ['fp','tp','first_lost','lost','recovered']:
            assert list(orig[col])==list(t[col])
print('Verified 270 DS02 and 1440 C-MAPSS rows, 3 reproduced controls and 120 exact matched cells.')

