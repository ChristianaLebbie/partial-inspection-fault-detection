"""Independent checks on cohort separation, labels, raw baselines and exports."""
from exp91 import r,np,pd,ap
from exp100 import panels

def main():
    seen=set()
    for family in ['primary','transfer']:
        names=panels if family=='primary' else panels+['phm08']
        d=pd.read_csv(r/f'exp100_{family}_scores.csv')
        tests=pd.read_csv(r/f'exp100_{family}_tests.csv')
        assert set(d.panel)==set(names) and len(tests)==2*len(names)
        if family=='transfer':
            with np.load(r/'predictions/exp100_transfer.npz') as z:
                panel=z['panel']
                p=z['p']
                ids=z['ids']
        for i,name in enumerate(names):
            folder=r.parent/'data'
            if name=='phm08':
                raw=np.loadtxt(folder/'exp96_mirror.txt')
            elif family=='transfer':
                raw=np.loadtxt(folder/f'exp64_external/test_{name.upper()}.txt')
            else:
                raw=np.loadtxt(folder/f'cmapss/train_{name.upper()}.txt')
            keys=set(map(tuple,raw[:,5:]))
            assert not keys.intersection(seen)
            seen.update(keys)
            u=raw[:,0].astype(int)
            final=np.zeros(u.max())
            if family=='transfer' and name!='phm08':
                final=np.loadtxt(folder/f'exp64_external/RUL_{name.upper()}.txt')
            y=final[u-1]+pd.Series(u).groupby(u).cumcount(ascending=False).values<=30
            sample=d[d.panel==name]
            assert sorted(sample.seed)==([0,1,2] if family=='primary' else [0])
            for row in sample.itertuples():
                if family=='primary':
                    with np.load(r/f'predictions/exp57_{name}_STACK_CHS_s{row.seed}.npz') as z:
                        prob=z['p']
                else:
                    np.testing.assert_array_equal(ids[panel==i],u+1000*i)
                    prob=p[panel==i]
                assert abs(row.stack-ap(y,prob))<1e-10
                assert row.engines==len(np.unique(u)) and row.positive_engines==len(np.unique(u[y]))
                assert row.cycles==len(y) and row.positive_cycles==y.sum()
            for key in ['stack','generic']:
                test=tests[(tests.panel==name)&(tests.control==key)]
                assert len(test)==1
                z=test.iloc[0]
                assert abs(z.delta-(sample.full-sample[key]).mean())<1e-12
                assert z.lower<=z.upper
        print(family,'checked',len(d),'runs, wins over stack',int((d.full>d['stack']).sum()))

if __name__=='__main__':
    main()
