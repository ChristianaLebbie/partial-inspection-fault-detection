"""Reconcile all 158 counts against 157, including both evaluation modes."""
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp158_fleets.csv')
b=pd.read_csv(r/'exp157_fleets.csv')
s=pd.read_csv(r/'exp158_summary.csv')
p=pd.read_csv(r/'exp158_paired.csv')
k=['j','panel','corrupted']
assert len(a)==2160 and len(s)==18 and len(p)==16
assert not a.duplicated(k+['method','mode']).any()
for mode,prev in [('audit','retrospective'),('blocked','blocked')]:
    def get(d,m,name):
        return d[(d['mode']==m)&(d.method==name)].set_index(k).sort_index()
    fixed=get(b,prev,'quarter')
    for name in a.method.unique():
        t=get(a,mode,name)
        assert t.index.equals(fixed.index)
        if name in ('previous','fixed'):
            other=get(b,prev,'endpoints' if name=='previous' else 'quarter')
            for col in ['tp','fp','near_fp','lost','first_lost','added','recovered']:
                assert (t[col]==other[col]).all()
        assert (t.tp+t.lost-t.recovered==fixed.tp+fixed.lost-fixed.recovered).all()
        ok=(100*t.fp<=t.n)&(100*t.near_fp<=t.near)&(100*(t.fp-t.near_fp)<=t.n-t.near)
        assert (ok==t.passed).all()
        z=s[(s['mode']==mode)&(s.rule==name)].iloc[0]
        assert (z.tp,z.fp,z.first_lost,z.pass_count)==(t.tp.sum(),t.fp.sum(),t.first_lost.sum(),ok.sum())
        if name in ['ordered','consensus']:
            assert ok.all()
            if mode=='audit': assert (t.fp==fixed.fp).all()
        if mode=='audit':
            assert z.first_lost==628-z.recovered87+55-z.retained55+z.newly_lost_common-z.new_both_missed
for x in p.itertuples():
    z=s[s['mode']==x.mode].set_index('rule')[['tp','first_lost']]
    diff=z.loc[x.rule]-z.loc[x.comparator]
    assert x.saved-x.lost==x.net==(diff.tp if x.endpoint=='true_calls' else -diff.first_lost)
print('Verified all 2160 conditions, 16 contrasts and Experiment 157 controls.')

