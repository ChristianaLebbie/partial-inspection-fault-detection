"""Independent exact sign distribution and matched-baseline checks."""
from exp126 import np,pd,out,aps,replay,average_precision_score
from exp126_identity import combine

def validate_p(d):
    signs=1-2*((np.arange(2**len(d))[:,None]>>np.arange(len(d)))&1)
    return np.mean((signs*d).sum(1)>=d.sum()-1e-12)

def adjusted(p):
    values=sorted(p)
    return [min(1,max((len(values)-i)*v for i,v in enumerate(values) if v<=x)) for x in p]

def check():
    for identity in (False,True):
        name='exp126_identity' if identity else 'exp126'
        a,b,s=[pd.read_csv(out/f'{name}_{k}.csv') for k in ['masks','bearings','summary']]
        keys=['panel','rate']+([] if identity else ['lag'])
        fields=keys+['condition','bearing']
        assert not a.duplicated(fields+['mask']).any()
        assert len(a)==135*(4 if identity else 15)
        np.testing.assert_allclose(a.drop(columns='mask').groupby(fields).mean().reset_index(),b,atol=1e-12)
        for panel in (123,124):
            ref=pd.read_csv(out/f'exp{panel}_masks.csv')
            v=a[a.panel==panel].merge(ref[['condition','bearing','mask','equal']],on=['condition','bearing','mask'],suffixes=('','_ref'))
            assert len(v)==len(a[a.panel==panel])
            np.testing.assert_allclose(v['clean' if identity else 'fresh'],v.equal_ref,atol=1e-12,rtol=0)
        for key,v in b.groupby(keys):
            row=s.set_index(keys).loc[key]
            score=v.guarded if identity else v.decay
            d=score-v.equal
            assert abs(row.gain-d.mean())<1e-12
            assert abs(row.p-validate_p(d.to_numpy()))<1e-12
            assert row.wins==(d>1e-12).sum() and row.losses==(d< -1e-12).sum()
            if identity:
                assert abs(row.p_current-validate_p((score-v.current).to_numpy()))<1e-12
        if identity:
            np.testing.assert_allclose(adjusted(s.p),s.holm)
            np.testing.assert_allclose(adjusted(s.p_current),s.holm_current)
        else:
            for _,v in s[s.lag>0].groupby('panel'):
                np.testing.assert_allclose(adjusted(v.p),v.holm)
    scores=np.array([[.3,.3,.9,.1],[.2,.3,.7,.4]])
    y=np.array([1,0,1,0])
    np.testing.assert_allclose(aps(scores,y),[average_precision_score(y,v) for v in scores])
    age,d=replay(np.ones(4),np.arange(4)/4,np.zeros((1,4)),1,2)
    np.testing.assert_array_equal(age,[[0,0,2,2]])
    np.testing.assert_allclose(d['equal'],[[.5,.625,.5,.625]])
    np.testing.assert_allclose(combine(np.ones(3),np.zeros(3),4,np.array([4,5,5]),np.array([1,1,0],bool)),[.5,1,.5])
    print('Verified 2565 rows, both archives, exact tests, Holm corrections and temporal checks.')

if __name__=='__main__':
    check()
