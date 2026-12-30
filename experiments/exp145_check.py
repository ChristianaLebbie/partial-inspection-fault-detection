"""Check the replays, acquisition decisions and optimistic bound independently."""
from exp145 import np,pd,r,Path,sys,frontier
t=pd.read_csv(r/'exp145_results.csv')
b=pd.read_csv(r/'exp145_feasibility.csv').set_index(['group','seed','dirty'])
a=pd.read_csv(r/'exp144_results.csv').set_index(['group','seed','dirty','evidence','mode'])
assert len(t)==300 and len(b)==30 and not t.duplicated(['group','seed','dirty','method']).any()
assert np.allclose(t.rate,(t.fp+t.added-t.cleared)/t.n)
assert (t.first_lost<=t.lost).all() and (t.intact_lost<=t.lost).all()
for key,g in t.groupby(['group','seed','dirty']):
    m=g.set_index('method')
    for method in ['all_protect','all_budget','history_protect','history_budget']:
        name,mode=method.split('_')
        z=a.loc[(*key,'acquire' if name=='all' else name,mode)]
        for c in ['n','fp','recovered','added','cleared','lost','intact_lost','first','first_lost']:
            assert z[c]==m.loc[method,c]
        assert z.extra_readings==9*m.loc[method,'purchases']
    for c in ['cleared','lost','intact_lost','first_lost']:
        assert m.loc['select',c]==m.loc['select_lean',c]
    assert m.loc['select_lean','purchases']<=m.loc['select','purchases']
    assert m[m.lost==0].cleared.max()<=b.loc[key,'oracle_max_safe']
    assert m.loc['select','purchases']>=m.loc['select','lost']+m.loc['select','cleared']
    if b.loc[key,'shortfall']>0: assert not ((m.rate<=.01)&(m.lost==0)).any()
rng=np.random.default_rng(145)
for _ in range(100):
    x=pd.DataFrame(rng.integers(0,6,(60,2)),columns=['h','a'])
    x['truth']=rng.random(60)<.5
    positive=x[x.truth]
    direct=sum(not ((positive.h<=z.h)&(positive.a<=z.a)).any() for z in x[~x.truth].itertuples())
    assert direct==frontier(x)
print('All baseline, accounting, equivalence and dominance checks passed.')

