"""Verify archived baselines, paired tests and CARE contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd

r=Path(__file__).resolve().parents[1]/'results'
def read(key):
    return pd.read_csv(r/f'exp125_{key}.csv')

def check():
    a=read('masks')
    b=read('bearings')
    t=read('summary')
    assert len(a)==135 and len(b)==27 and len(t)==8
    assert not a.duplicated(['panel','condition','bearing','mask']).any()
    assert a.iloc[:,4:].apply(lambda c:c.between(0,1).all()).all()
    np.testing.assert_allclose(a.drop(columns='mask').groupby(['panel','condition','bearing']).mean().reset_index(),b,atol=1e-12,rtol=0)
    for panel in (123,124):
        keys=['condition','bearing','mask']
        ref=pd.read_csv(r/f'exp{panel}_masks.csv').set_index(keys).sort_index()
        x=a[a.panel==panel].set_index(keys).sort_index()
        assert ref.index.equals(x.index)
        np.testing.assert_allclose(ref.equal,x.equal,rtol=0,atol=1e-12)
    for row in t.itertuples():
        u=b[b.panel==row.panel]
        d=u['rank']-u[row.control]
        assert (row.wins,row.losses,row.ties)==((d>1e-12).sum(),(d< -1e-12).sum(),(d.abs()<=1e-12).sum())
        sums=[0.]
        for v in d:
            sums+=[w+v for w in sums]
        assert sum(w<=5e-13 for w in sums)/len(sums)==row.p_one_sided
        np.testing.assert_allclose([row.rank_ap,row.reference,row.gain],[u['rank'].mean(),u[row.control].mean(),d.mean()],rtol=0,atol=1e-12)
    care=read('care_masks')
    assert len(care)==6
    for row in read('care').itertuples():
        v=care[care.farm==row.farm]
        assert len(v)==3 and row.lower<=row.gain<=row.upper
        assert abs(row.gain-(v['rank']-v.equal).mean())<1e-12
    print('Verified 135 exact baseline matches, 8 paired tests and 2 farm contrasts.')

if __name__=='__main__':
    check()
