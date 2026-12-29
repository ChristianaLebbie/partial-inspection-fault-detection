from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp135_rates.csv')
b=pd.read_csv(r/'exp134_detector.csv')
assert len(a)==540 and (a.hit<=a.n).all() and (a.hit>=0).all()
assert len(pd.read_csv(r/'exp135_thresholds.csv'))==30
for method,col in [('instant','instant'),('legacy','union'),('history4','reference133')]:
    t=a.query("setting=='calibration' and method==@method").groupby(['kind','sd']).hit.sum()
    assert t.equals(b.groupby(['kind',b.mag.abs()])[col].sum())
s=a.groupby(['setting','kind','sd','method'])[['n','hit']].sum()
s['pct']=100*s.hit/s.n
print(s.pct.unstack().round(4).to_string())
print(s.loc['roc','clean',0])
p=pd.read_csv(r/'exp135_pairs.csv')
assert len(p)==12
for row in p.itertuples():
    t=s.loc[row.setting,row.kind,2]
    assert t.loc['learned','hit']-t.loc[row.control,'hit']==row.difference
print(p.to_string(index=False))

roc=a.query("setting=='roc' and kind=='clean'")
assert roc.groupby(['seed','target']).hit.nunique().max()==1
assert roc.groupby('method').hit.sum().eq(2095).all()
assert p.query("setting=='roc'").lo.gt(0).all()
