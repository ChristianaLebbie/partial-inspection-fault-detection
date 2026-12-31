from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp166_engines.csv')
b=pd.read_csv(r/'exp165_engines.csv').query("rule=='agreement'").set_index('engine')
assert len(a)==250 and not a.duplicated(['engine','method']).any()
for name,d in a.groupby('method'):
    z=d.set_index('engine')
    assert (z.tp==b.tp-z.lost+z.recovered).all()
    assert (z.fp==b.fp-z.cleared+z.added).all()
    assert z.positive.sum()==775 and z.negative.sum()==772
    assert z.kept.isin([0,1]).all()
    assert z.reviews.sum()==(0 if name=='original' else 815)
e=pd.read_csv(r/'exp166_events.csv')
assert e['first'].sum()==25 and len(e)==52 and e.original.all()
assert (e['first']==(e.rul<=30)).all()
d=a.query("method=='two_way'").set_index('engine')
assert (e[e['first']].set_index('unit').review.sort_index()==d.kept).all()
assert (e[e.rul>30].groupby('unit').review.sum().reindex(d.index,fill_value=0)==d.fp-d.added).all()
print(d[(b.fp>0)|(d.fp>0)][['fp','kept','cleared','lost','recovered','added']])
print(e[e.rul>30].groupby('unit').rul.agg(['min','max','size']))
t=pd.read_csv(r/'exp166_timing.csv').query("method=='two_way'")
assert len(t)==25 and (t.delay==t.first_cycle-t.reference_cycle).all()
assert ((t.delay<0).sum(),(t.delay==0).sum(),(t.delay>0).sum())==(1,6,18)
