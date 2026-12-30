"""Validate the three-state accounting against 146 and compare observed rates."""
from pathlib import Path
import pandas as pd
import numpy as np
r=Path(__file__).resolve().parents[1]/'results'
s=pd.read_csv(r/'exp147_results.csv')
ref=pd.read_csv(r/'exp146_results.csv').query("model=='augmented' and mode=='budget'").set_index(['j','dirty'])
c=pd.read_csv(r/'exp147_calibration.csv')
assert len(s)==120 and len(c)==5 and not s.duplicated(['mode','j','dirty']).any()
assert (c.budget008>=c.budget009).all()
for z in s.itertuples():
    a=ref.loc[z.j,z.dirty]
    for col in ['n','positives','original_fp','recovered','added','first','near']:
        assert getattr(a,col)==getattr(z,col)
    assert z.original_tp==a.tp-a.recovered+a.lost
    assert z.fp==z.original_fp-z.cleared+z.added
    assert z.tp==z.original_tp-z.lost+z.recovered
    assert z.lost<=z.positive_watch and z.first_lost<=z.lost and z.intact_lost<=z.lost
    assert z.near_watch+z.near_fp<=z.near
    assert z.watch==z.near_watch+z.distant_watch+z.positive_watch
    assert z.watch+z.routine+z.tp+z.fp==z.positives+z.n
    assert np.isclose(z.rate,z.fp/z.n) and np.isclose(z.either_rate,(z.fp+z.watch-z.positive_watch)/z.n)
    if z.mode=='preserve': assert z.lost==z.cleared==0
s['pass']=s.rate<=.01
s['both']=s.either_rate<=.01
s['net']=s.recovered+s.cleared-s.added-s.lost
print(s.groupby('mode').agg({'pass':'sum','rate':'max','lost':'sum','first_lost':'sum','cleared':'sum','net':'sum','both':'sum','either_rate':'max'}).to_string())
print(s.groupby(['mode','dirty'])[['lost','near_watch','positive_watch','distant_watch','tp','fp','near','watch']].sum().to_string())
print('All checks passed.')

