"""Independent baseline/label audit and causal feature prefix check."""
from exp101 import names,test_features,np,pd,r,ap

def main():
    results=pd.read_csv(r/'exp101_scores.csv').set_index('cohort')
    tests=pd.read_csv(r/'exp101_tests.csv')
    assert len(tests)==10 and len(results)==5
    with np.load(r/'predictions/exp101_transfer.npz') as z:
        data=dict(z)
    for i,name in enumerate(names):
        root=r.parent/'data'
        if i<2:
            file=root/f'cmapss/train_{name.upper()}.txt'
        elif i==2:
            file=root/'exp96_mirror.txt'
        else:
            file=root/f'exp64_external/test_{name[:5].upper()}.txt'
        raw=np.loadtxt(file)
        u=raw[:,0].astype(int)-1
        t=raw[:,1].astype(int)
        ix=data['panel']==i
        np.testing.assert_array_equal(u+1+i*1000,data['ids'][ix])
        np.testing.assert_array_equal(t,data['t'][ix])
        remaining=pd.Series(u).groupby(u).cumcount(ascending=False).values
        if i>=3:
            remaining=remaining+np.loadtxt(root/f'exp64_external/RUL_{name[:5].upper()}.txt',dtype=int)[u]
        y=remaining<=30
        row=results.loc[name]
        assert row.positive_cycles==y.sum() and row.cycles==len(u)
        assert row.engines==len(np.unique(u)) and row.positive_engines==len(np.unique(u[y]))
        assert abs(ap(y,data['p'][ix])-row['stack'])<1e-12
        vals={k:data[k][ix][None,:] for k in 'pchsg'}
        x,_=test_features(vals,0,u,t)
        stop=len(u)//2
        past,_=test_features({k:v[:,:stop] for k,v in vals.items()},0,u[:stop],t[:stop])
        np.testing.assert_allclose(past,x[:stop],rtol=0,atol=1e-12)
        for key in ['stack','generic']:
            matches=tests[(tests.cohort==name)&(tests.control==key)]
            assert len(matches)==1
            z=matches.iloc[0]
            assert abs(z.delta-(row.full-row[key]))<1e-12 and z.lower<=z.upper
        print(name,'verified')

if __name__=='__main__':
    main()
