"""154 | N-CMAPSS DS02-006 independent engine adaptation."""
import hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from scipy.stats import binomtest
r=Path(__file__).resolve().parents[1]/'results'
FIT=[2,5,10,16]
CAL=[18,20]
TEST=[11,14,15]
sha='47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765'
methods=['adaptive','quarter','equal','pool']
def verify(path):
    with open(path,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==sha

def names(f,name):
    return [x.decode().strip() for x in f[name][:].ravel()]

def flights(f,split):
    aux=f['A_'+split][:,:2].astype(int)
    u,c=aux.T
    assert set(u)==set(FIT+CAL if split=='dev' else TEST)
    idx=np.r_[0,np.flatnonzero((np.diff(u)!=0)|(np.diff(c)!=0))+1,len(u)]
    for i,k in zip(idx[:-1],idx[1:]):
        # Subsample at ten-second intervals, retaining only flight-level outputs.
        w=f['W_'+split][i:k][::10].copy()
        x=f['X_s_'+split][i:k][::10].copy()
        y=f['Y_'+split][i:k].ravel()
        assert np.all(y==y[0])
        yield u[i],c[i],int(y[0]),w,x

def extract(path):
    verify(path)
    with h5py.File(path,'r') as f:
        cols=names(f,'X_s_var')
        assert len(cols)==14 and {'T30','Ps30'}<=set(cols)
        dev=list(flights(f,'dev'))
        fit=[z for z in dev if z[0] in FIT]
        reg=make_pipeline(StandardScaler(),PolynomialFeatures(3,include_bias=False),Ridge(alpha=.1))
        reg.fit(np.vstack([z[3] for z in fit]),np.vstack([z[4] for z in fit]))
        rows=[]
        for block in [dev,flights(f,'test')]:
            for u,c,y,w,x in block:
                rows.append([u,c,y,*w.mean(axis=0),*(x-reg.predict(w)).mean(axis=0)])
    df=pd.DataFrame(rows,columns=['unit','cycle','life','alt','mach','tra','temp']+cols)
    df=df.sort_values(['unit','cycle']).reset_index(drop=True)
    assert not df.duplicated(['unit','cycle']).any() and np.isfinite(df).all().all()
    assert (df.groupby('unit').cycle.diff().dropna()==1).all()
    assert (df.life==df.groupby('unit').cycle.transform('max')-df.cycle).all()
    return df,cols

def ew(d,u,span):
    z=d.groupby(u,sort=False).ewm(span=span,adjust=False,ignore_na=True).mean().droplevel(0)
    assert z.index.equals(d.index)
    return z.fillna(0)
def clf(X,y,ix):
    return make_pipeline(StandardScaler(),LogisticRegression(C=.05,max_iter=500)).fit(X[ix],y[ix])
def replay(df,cols):
    u=df.unit.to_numpy()
    fit=np.isin(u,FIT)
    cal=np.isin(u,CAL)
    y=df.life.to_numpy()<=30
    w=df[['alt','mach','tra','temp']]
    w=(w-w[fit].mean())/w[fit].std()
    prior=ew(w,u,5).groupby(u).shift()
    change=np.sqrt(((w-prior)**2).mean(axis=1)).fillna(np.inf).to_numpy()
    stable=change<=np.median(change[fit])
    x=(df[cols]-df.loc[fit,cols].mean())/df.loc[fit,cols].std()
    targets=['T30','Ps30']
    companions=x.drop(columns=targets)
    output=[]
    for j in range(15):
        rng=np.random.default_rng(154000+j)
        mask=rng.random(companions.shape).argsort(axis=1).argsort(axis=1)<6
        obs=companions.where(mask)
        level=ew(obs,u,5)
        gap=level-ew(obs,u,16)
        X=np.column_stack([level,gap])
        pool=clf(X,y,fit)
        pooled=pool.decision_function(X)
        spec=np.zeros(len(y))
        for ix in [stable,~stable]:
            spec[ix]=clf(X,y,fit&ix).decision_function(X[ix])
        q=.75*pooled+.25*spec
        eq=.5*pooled+.5*spec
        scores=dict(adaptive=np.where(stable,eq,q),quarter=q,equal=eq,pool=pooled)
        for target in targets:
            raw=x[target].to_numpy()
            reg=Ridge(alpha=10).fit(X[fit],raw[fit])
            expected=reg.predict(X)
            diag=clf(np.column_stack([X,raw]),y,fit)
            def predict(v):
                return diag.decision_function(np.column_stack([X,v]))
            intact=predict(raw)
            def threshold(s):
                return np.quantile(s[cal&~y],.99,method='higher')
            cut=threshold(intact)
            discrepancy=np.quantile(abs(raw[cal]-expected[cal]),.99,method='higher')
            agree=(pooled>threshold(pooled))&(predict(expected)>cut)
            repeated=pd.Series(agree).groupby(u).rolling(3).sum().droplevel(0).eq(3).to_numpy()
            on=df.cycle.to_numpy()>10
            pulse=on&(rng.random(len(y))<.35)
            for kind,shape in [('clean',np.zeros(len(y))),('bias',on),('drift',np.clip((df.cycle.to_numpy()-10)/30,0,1)),('intermittent',pulse)]:
                for mag in ([0] if kind=='clean' else [-2,2]):
                    seen=raw+shape*mag
                    keep=predict(seen)>cut
                    extra=~keep&repeated&(np.abs(seen-expected)>discrepancy)
                    first=np.zeros(len(u),bool)
                    if not mag:
                        ix=np.flatnonzero(keep&y)
                        first[ix[np.unique(u[ix],return_index=True)[1]]]=True
                    t=pd.DataFrame(dict(unit=u,j=j,target=target,kind=kind,dirty=bool(mag),life=df.life,keep=keep,extra=extra,first=first,stable=stable,**scores))
                    output.append(t[~fit&(on if mag else True)])
    return pd.concat(output,ignore_index=True)
 
def feasible(g,name):
    z=g[g.life>30]
    near=z.life<=45
    cap=[int(near.sum())//100,int((~near).sum())//100]
    a,b=int(z.extra[near].sum()),int(z.extra[~near].sum())
    if a>cap[0] or b>cap[1]: return {}
    t=z[z.keep]
    tab=pd.DataFrame(dict(score=t[name],near=(t.life<=45).astype(int),far=(t.life>45).astype(int)))
    options={}
    for score,x,y in tab.groupby('score').sum().iloc[::-1].itertuples():
        options[a+b]=score
        a+=x
        b+=y
        if a>cap[0] or b>cap[1]: break
    else:
        options[a+b]=-np.inf
    return options

def score(df,cols):
    d=replay(df,cols)
    dev=d[d.unit.isin(CAL)]
    test=d[d.unit.isin(TEST)]
    cuts={}
    for name in methods:
        opts=[feasible(g,name) for _,g in dev.groupby(['j','dirty'])]
        if any(not o for o in opts):
            raise ValueError('Fixed additions exceed the calibration budget')
        cuts[name]=max(o[max(o)] for o in opts)
    print('calibration',cuts)
    tables=[]
    matches=[]
    for (j,dirty),g in test.groupby(['j','dirty']):
        opts={name:feasible(g,name) for name in methods}
        common=set.intersection(*(set(t) for t in opts.values()))
        matches.append([j,dirty,len(common),max(common) if common else -1])
        calls=[('frozen','retain',g.keep),('frozen','guard',g.keep|g.extra)]
        for name in methods:
            confirm=g.keep&(g[name]>cuts[name])
            calls.append(('frozen',name,confirm|g.extra))
            if name=='adaptive': calls.append(('frozen','confirm_only',confirm))
            if common:
                calls.append(('matched',name,(g.keep&(g[name]>opts[name][max(common)]))|g.extra))
        y=g.life<=30
        near=g.life.between(31,45)
        for mode,name,out in calls:
            m=pd.DataFrame(dict(n=~y,positive=y,tp=y&out,fp=~y&out,near=near,near_fp=near&out,
                    first=g['first'],first_lost=g['first']&~out,lost=y&g.keep&~out,recovered=y&~g.keep&out,
                    cleared=~y&g.keep&~out,added=~y&~g.keep&out,stable_count=g.stable))
            tables.append(m.groupby([g.unit,g.kind]).sum().reset_index().assign(j=j,dirty=dirty,method=name,mode=mode))
    cells=pd.concat(tables,ignore_index=True)
    cells.to_csv(r/'exp154_cells.csv',index=False)
    groups=cells.drop(columns=['unit','kind']).groupby(['mode','method','j','dirty']).sum().reset_index()
    groups['overall']=groups.fp/groups.n
    groups['near_rate']=groups.near_fp/groups.near
    groups['far_rate']=(groups.fp-groups.near_fp)/(groups.n-groups.near)
    groups['passed']=groups[['overall','near_rate','far_rate']].le(.01).all(axis=1)
    groups.to_csv(r/'exp154_conditions.csv',index=False)
    pd.DataFrame(matches,columns=['j','dirty','choices','matched_fp']).to_csv(r/'exp154_matching.csv',index=False)
    pd.Series(cuts,name='cut').rename_axis('method').to_csv(r/'exp154_cuts.csv')
    print(groups.groupby(['mode','method'])[['tp','fp','first','first_lost','lost','recovered','added','cleared','passed']].sum().to_string())
    diffs=[]
    for mode,block in cells.groupby('mode'):
        t=block.groupby(['unit','method']).first_lost.sum().unstack()
        delta=t.quarter-t.adaptive
        n=int((delta!=0).sum())
        p=binomtest(int((delta>0).sum()),n).pvalue if n else 1.
        diffs.append([mode,*delta.reindex(TEST).tolist(),n,p])
    pd.DataFrame(diffs,columns=['mode','unit11','unit14','unit15','non_ties','p']).to_csv(r/'exp154_sign.csv',index=False)
    print(diffs)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        score(*extract(sys.argv[1]))

