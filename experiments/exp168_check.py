from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
keys=['target','kind','sign','rule','engine']
ref=pd.read_csv(r/'exp167_engines.csv')
records=[]
for prefix in ['exp167','exp168','exp168_time','exp168_extra']:
    a=pd.read_csv(r/f'{prefix}_engines.csv')
    assert not a.duplicated(keys).any()
    assert len(a)==(1400 if prefix=='exp167' else 1750)
    pd.testing.assert_frame_equal(a[a.rule=='retain'].reset_index(drop=True),ref[ref.rule=='retain'].reset_index(drop=True))
    g=a.groupby(['target','kind','sign','engine']).ngroup()
    assert (a.tp+a.lost-a.recovered).groupby(g).nunique().max()==1
    assert (a.tp-a.fp-a.corrections+a.harms).groupby(g).nunique().max()==1
    assert (a.early+a.healthy==a.fp).all()
    b=pd.read_csv(r/f'{prefix}_detector.csv')
    for t,v in b.groupby('target'):
        clean=v[v.kind=='clean']
        records.append([prefix,t,v.detected.sum(),v.injected.sum(),clean.false_flags.sum(),clean.observed.sum()])
    c=pd.read_csv(r/f'{prefix}_summary.csv')
    assert ((c.fp<=7)&(c.kept==25)).equals(c.pass_both)
    print(prefix,c.pass_both.sum(),c[c.rule=='strict'].fp.max())
p=pd.DataFrame(records,columns='variant channel detected injected clean_flags clean_total'.split())
p.to_csv(r/'exp168_comparison.csv',index=False)
print(p.to_string(index=False))
