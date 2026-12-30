from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
s=pd.read_csv(r/'exp140_schedules.csv')
p=pd.read_csv(r/'exp140_results.csv')
c=pd.read_csv(r/'exp140_calibration.csv')
b=pd.read_csv(r/'exp139_results.csv').set_index(['cohort','condition','method'])
assert len(s)==126 and len(c)==150 and len(p)==42
for key,t in s.groupby(['group','sample','seed']):
    orig=t[t.method=='original'].iloc[0]
    assert len(t)==7 and t.method.nunique()==7
    assert (t.tp==orig.tp+t.rescued-t.lost).all()
    assert (t.fp==orig.fp+t.added-t.cleared).all()
    assert (t.first_lost<=t.lost).all() and (t.intact_lost<=t.lost).all()
for z in p.itertuples():
    if z.group!='fresh_schedule' and z.method in ['original','guard']:
        old=b.loc[z.group,'unaltered' if z.sample=='clean' else z.sample,'retain' if z.method=='original' else 'agreement3']
        assert z.tp==old.tp and z.fp==old.fp
    assert abs(z.fp/z.negative-z.far)<1e-12
s['rate']=s.fp/s.negative*100
print(s.groupby('method').agg({'rate':['max',lambda x:(x<=1).sum()],'lost':'sum','first_lost':'sum','intact_lost':'sum','cleared':'sum','added':'sum'}).to_string())
print(c.groupby(['method','fold']).remaining.min().unstack().to_string())
print(s[s.rate>1][['method','group','sample','seed','rate']].to_string(index=False))
