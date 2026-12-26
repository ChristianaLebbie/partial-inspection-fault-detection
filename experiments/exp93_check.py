"""Secondary leave-one-engine-out influence diagnostic on fixed scores."""
from exp93 import *
from exp91 import weighted_ap

def check():
    d=pd.read_csv(r/'exp93_seeds.csv')
    tests=pd.read_csv(r/'exp93_tests.csv')
    assert len(tests)==20 and len(d)==15
    for row in tests.itertuples():
        sub=d[d.dataset==row.dataset]
        assert len(sub)==3
        assert abs((sub.full-sub[row.control]).mean()-row.delta)<1e-12
    sets={name:load_cmapss(name.upper()) for name in engines}
    report=[]
    for target in ['fd003','fd004']:
        ds=sets[target]
        ids,u=np.unique(ds.unit,return_inverse=True)
        u=u.ravel()
        w=1-np.eye(len(ids),dtype=np.int32)
        def drops(p):
            i=np.argsort(-p)
            return weighted_ap(u[i],np.asarray(ds.y,int)[i],np.r_[np.diff(p[i])!=0,True],w)
        diffs=[]
        for seed in range(3):
            train=[]
            labels=[]
            for name,src in sets.items():
                if name!=target:
                    train.append(features(name,src,np.unique(src.unit,return_inverse=True)[1].ravel(),seed)[0])
                    labels.extend(src.y)
            x,controls=features(target,ds,u,seed)
            model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
            p=model.fit(np.vstack(train),labels).decision_function(x)
            ref=d[(d.dataset==target)&(d.seed==seed)].iloc[0]
            assert abs(ap(ds.y,p)-ref.full)<1e-10
            assert ap(ds.y,p)>ap(ds.y,controls[0])
            diffs.append(drops(p)-drops(controls[0]))
        delta=np.mean(diffs,axis=0)
        report.append(dict(dataset=target,omissions=len(ids),positive=int((delta>0).sum()),minimum=delta.min(),maximum=delta.max()))
    print(report)
    pd.DataFrame(report).to_csv(r/'exp93_influence.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
