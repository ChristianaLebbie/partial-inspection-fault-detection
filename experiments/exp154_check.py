"""Verify Experiment 154 counts, matches and failure attribution."""
from exp154 import *
a=pd.read_csv(r/'exp154_conditions.csv')
b=pd.read_csv(r/'exp154_cells.csv')
match=pd.read_csv(r/'exp154_matching.csv').set_index(['j','dirty'])
keys=['j','dirty']
assert len(match)==30 and not match.index.has_duplicates
assert set(b.unit)==set(TEST) and not b.duplicated(keys+['unit','kind','method','mode']).any()
assert not a.duplicated(keys+['method','mode']).any()
base=a.query("method=='retain'").set_index(keys).sort_index()
assert len(base)==30
for (mode,name),g in a.groupby(['mode','method']):
    t=g.set_index(keys).sort_index()
    ref=base.loc[t.index]
    for k in ['positive','n','first','near']:
        assert (t[k]==ref[k]).all()
    assert (t.tp==ref.tp+t.recovered-t.lost).all()
    assert (t.fp==ref.fp+t.added-t.cleared).all()
    assert (t.first_lost<=t.lost).all() and (t.first_lost<=t['first']).all()
    ok=(100*t.fp<=t.n)&(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)
    assert (ok==t.passed).all()
    if mode=='matched':
        assert t.index.equals(match[match.choices>0].index)
        assert (match.loc[t.index].matched_fp==t.fp).all() and ok.all()
    else: assert len(t)==30
# Isolate the fixed additions by subtracting confirmation-only calls.
frozen=a.query("mode=='frozen'")
ad=frozen.query("method=='adaptive'").set_index(keys)
co=frozen.query("method=='confirm_only'").set_index(keys)
assert (ad.fp-co.fp==ad.added).all() and (ad.tp-co.tp==ad.recovered).all()
extras=ad.near_fp-co.near_fp
impossible=(extras*100>ad.near)|((ad.added-extras)*100>ad.n-ad.near)
assert (impossible==match.choices.eq(0)).all()
print('Infeasible from additions alone',impossible.sum())
print('Verified conditions',len(a))
t=b.query("mode=='frozen' and method=='adaptive'")
print(t.groupby(['unit','kind'])[['n','fp','tp','added','recovered','lost','first_lost']].sum())
# Examine engine profiles without training or changing a model.
df,cols=extract(sys.argv[1])
p=df.groupby('unit')[['alt','mach','tra','temp']].mean()
print(p)


