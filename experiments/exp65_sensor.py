"""External stress test. Never feed the clean counterpart to the policy."""
from exp59_fixed import np,pd,root
from xgboost import XGBClassifier
import zipfile,json,hashlib
folder=root/'data'/'exp65'
path=folder/'sensors.zip'
meta=json.loads((folder/'meta.json').read_text(encoding='utf-8-sig'))
assert 'md5:'+hashlib.md5(path.read_bytes()).hexdigest()==next(x['checksum'] for x in meta['files'] if x['key']=='data.zip')
archive=zipfile.ZipFile(path)
def load(key):
    df=pd.read_csv(archive.open('data_'+key+'.csv'),encoding='latin1')
    assert np.array_equal(df.iloc[:,0],np.arange(72500))
    return df[[next(c for c in df if c.startswith('Temp_Inside_'+str(j)+' ')) for j in range(3)]].to_numpy(float)
base=load('standard')
train_types=['offset_1','drift_0_001','noise_10dB']
test_types=['offset_2','drift_0_0025','noise_0dB']
values={k:load(k) for k in train_types+test_types}
for v in values.values():
    assert np.array_equal(v[:,:2],base[:,:2]) and np.isfinite(v).all()
rng=np.random.default_rng(6507)
N=len(base)
order=np.repeat(np.array([rng.permutation(3) for _ in range(N//50)]),50,axis=0)
affected=order.argmax(1)
def features(x,a,b):
    r=np.arange(len(x))
    l=x[r,a]
    if b is None:return l[:,None]
    q=x[r,b]
    return np.c_[np.minimum(l,q),np.maximum(l,q),abs(l-q)]
def dataset(key,schedule,start,end):
    pos=np.arange(start,end)
    assert start%50==end%50==0
    sel=np.tile(pos,2)
    full=np.vstack([base[pos],values[key][pos]])
    x=np.take_along_axis(full,order[sel],axis=1)
    changed=full[:,2]!=base[sel,2]
    g=affected[sel]
    a=np.tile(schedule[pos],2)
    h=changed&(a!=g)
    v=changed&(a==g)
    shown=np.full(x.shape,np.nan)
    shown[np.arange(len(x)),a]=x[np.arange(len(x)),a]
    episodes=np.arange(len(a))//50
    past=pd.DataFrame(shown).groupby(episodes).ffill().shift().to_numpy(copy=True)
    past[::50]=np.nan
    design=np.c_[shown,past]
    return x,a,changed,h,v,np.where(changed,g,3),design
def model(x,y):
    return XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,n_jobs=1,
                         random_state=6507,tree_method='hist').fit(x,y)
rows=[]
for name in ['random','rotating']:
    schedule=rng.integers(3,size=N) if name=='random' else (np.arange(N)+np.repeat(rng.integers(3,size=N//50),50))%3
    def block(start,end):
        parts=[dataset(key,schedule,start,end) for key in train_types]
        return [np.concatenate(q) for q in zip(*parts)]
    x,a,y,h,v,label,design=block(0,36250)
    route=model(design,label)
    first=model(features(x,a,None),y)
    pairs=model(np.vstack([features(x,a,(a+k)%3) for k in [1,2]]),np.tile(y,2))
    fixed=[]
    for g in range(3):
        count=np.bincount(label[a==g],minlength=4)[:3]
        count[g]=-1
        fixed.append(count.argmax())
    def predict(data):
        x,a,y,h,v,label,design=data
        p=route.predict_proba(design)[:,:3].copy()
        p[np.arange(len(a)),a]=-1
        # Use identical random allocations for corresponding clean/defective episodes.
        blocksize=14500 if len(a)==87000 else 21750; offset=np.concatenate([np.tile(rng.integers(1,3,size=blocksize),2) for _ in range(len(a)//(2*blocksize))])
        actions=np.c_[np.array(fixed)[a],(a+offset)%3,p.argmax(1)]
        assert (a[:,None]!=actions).all()
        scores=np.column_stack([first.predict_proba(features(x,a,None))[:,1]]+
             [pairs.predict_proba(features(x,a,b))[:,1] for b in actions.T])
        return scores,actions
    cal=block(36250,50750)
    c=predict(cal)[0][~cal[2]]
    cut=np.r_[np.quantile(c[:,0],.993,method='higher'),np.quantile(c[:,1:],.9975,axis=0,method='higher'),np.quantile(c[:,0],.996,method='higher')]
    for key in test_types:
        data=dataset(key,schedule,50750,N)
        x,a,y,h,v,label,design=data
        p,actions=predict(data)
        b=p>cut[:4]
        b[:,1:] |= p[:,0:1]>cut[4]
        np.savez_compressed(root/'results'/'predictions'/f'exp65_sensor_{name}_{key}.npz',scores=p,cut=cut,first=a,actions=actions,label=label)
        for j,m in enumerate(['first','fixed','uniform','adaptive']):
            rows.append([name,key,m,h.sum(),v.sum(),b[h,j].mean(),b[v,j].mean(),100*b[~y,j].mean(),
                         (actions[h,j-1]==label[h]).mean() if j else 0])
df=pd.DataFrame(rows,columns=['schedule','defect','method','hidden_n','visible_n','hidden','visible','FA_per100','acquired_faulty'])
df.to_csv(root/'results'/'exp65_sensor.csv',index=False)
print(df[df.method=='adaptive'].round(4).to_string(index=False))
