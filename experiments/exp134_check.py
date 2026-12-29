"""Validate aggregate identities and report paired changes."""
from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
p=pd.read_csv(r/'exp134_policy.csv')
d=pd.read_csv(r/'exp134_detector.csv')
assert len(p)==64 and not p.duplicated(['method','panel','kind']).any()
assert len(d)==570 and (d.joint>=d.instant).all() and (d.joint<=d.n).all()
assert (p.net==p.rescued+p.cleared-p.lost-p.added).all()
g=p.set_index(['method','panel','kind'])
assert g.loc['guard'][['rescued','added']].equals(g.loc['learned'][['rescued','added']])
assert (g.loc['guard'][['lost','cleared','protected']]==0).all().all()
assert (g.loc['guard'].net==g.loc['learned'].net+g.loc['learned'].lost-g.loc['learned'].cleared).all()
for clean in [False,True]:
    a=p[p.kind.eq('clean')==clean].groupby('method').sum(numeric_only=True)
    assert a.n.nunique()==1 and a.n.iloc[0]==d[d.kind.eq('clean')==clean].n.sum()
    a['far']=100*(a.fp+a.added-a.cleared)/(a.n-a.positive)
    print(a.to_string())
print(p.query("kind!='clean' and method=='learned'").groupby('panel')[['lost','protected','cleared']].sum())
assert (d.union>=d.instant).all() and (d.union>=d.reference133).all() and (d.union<=d.n).all()
for mag in [1,2,4]:
    z=d[(d.mag.abs()==mag)|(d.mag==0)].groupby('kind')[['instant','joint','reference133','union','n']].sum()
    print(mag,z.assign(fast=100*z.instant/z.n,both=100*z.joint/z.n,combined=100*z.union/z.n,previous=100*z.reference133/z.n).to_string())

