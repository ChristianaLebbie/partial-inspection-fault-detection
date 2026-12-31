from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp167_engines.csv')
assert len(a)==1400 and not a.duplicated(['target','kind','sign','rule','engine']).any()
assert (a.early+a.healthy==a.fp).all()
g=a.groupby(['target','kind','sign','engine'])
assert (a.tp+a.lost-a.recovered).groupby(g.ngroup()).nunique().max()==1
assert (a.tp-a.fp-a.corrections+a.harms).groupby(g.ngroup()).nunique().max()==1
b=pd.read_csv(r/'exp167_summary.csv')
assert not b.pass_both.any() and (b.negative==772).all() and (b.positive==775).all()
print(b[b.kind!='clean'].groupby('rule')[['corrections','harms','lost','recovered','early','healthy']].sum().to_string())
print(b[(b.kind=='clean')&(b.rule=='replace')].to_string())
