"""Recompute aggregate tests and inspect fixed score distributions without retuning."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import beta,binom
from exp89 import score

d=pd.read_csv('results/exp89_test.csv')
t=pd.read_csv('results/exp89_tests.csv').iloc[0]
assert d.tp.iloc[1]-d.tp.iloc[0]==t.gain-t.loss
np.testing.assert_allclose(t.p,min(1,2*binom.cdf(min(t.gain,t.loss),t.gain+t.loss,.5)))
for a in d.itertuples():
    assert a.positive+a.negative==5045
    np.testing.assert_allclose(a.upper,beta.ppf(.99,a.fp+1,a.negative-a.fp))
    np.testing.assert_allclose(a.lower,beta.ppf(.01,a.tp,a.positive-a.tp+1) if a.tp else 0)
assert t.p<.02 and d.tp.iloc[1]<d.tp.iloc[0] and not t.passes
lock=pd.read_csv('results/exp89_lock.csv').set_index('model')
out=[]
for part,folder in zip(['validation','test'],map(Path,sys.argv[1:])):
    path=folder/(part+'_operational_readouts.csv')
    visits=pd.read_csv(path,usecols=['vehicle_id','time_step'])
    assert not visits.duplicated().any()
    s=score(path,Path(sys.argv[2])/'models')
    for key in d.model:
        x=s[key].to_numpy(dtype=float)
        assert np.isfinite(x).all()
        count=sum(x>lock.at[key,'cut'])
        row=lock.loc[key] if part=='validation' else d.set_index('model').loc[key]
        assert count==row.tp+row.fp
        out.append(dict(split=part,model=key,n=len(s),median=np.median(x),
                        q99=np.quantile(x,.99),q995=np.quantile(x,.995),maximum=x.max(),alarms=count))
df=pd.DataFrame(out)
print(df.to_string(index=False))
df.to_csv('results/exp89_scores.csv',index=False)
