"""Experiment 84. Within-truck changes in usage and histogram shape."""
from exp75 import DATA,root,GROUP_OF,np,pd,XGBClassifier,rank,upper
from scipy.stats import binomtest
profiles=['random','time_phase']
fleet=pd.read_csv(DATA/'train_tte.csv').set_index('vehicle_id').sort_index()
rng=np.random.default_rng(75001)
n=len(fleet)
split=np.empty(n,int)
split[rng.permutation(n)]=np.repeat([0,1,2],[9420,7065,7065])
repair=fleet.in_study_repair.to_numpy(bool)
end=fleet.length_of_study_time_step.to_numpy()
path=DATA/'train_operational_readouts.csv'
cols=pd.read_csv(path,nrows=0).columns[2:]
groups=[[c for c in cols if c.split('_')[0] in g] for g in GROUP_OF.values()]
assert sorted(sum(groups,[]))==sorted(cols)

def chunks():
    random=np.random.default_rng(75002)
    train_draw=np.random.default_rng(76001)
    carry=None
    last=-1
    def process(x):
        u=fleet.index.get_indexer(x.vehicle_id)
        time=x.time_step.to_numpy()
        assert (np.diff(u)>=0).all() and (np.diff(time)[np.diff(u)==0]>0).all()
        gap=end[u]-time
        hit=repair[u]&(gap>=0)&(gap<=24)
        a=np.empty(len(u),int)
        fit=split[u]==0
        a[fit]=train_draw.integers(3,size=fit.sum())
        a[~fit]=random.integers(3,size=(~fit).sum())
        return x,u,time,hit,[a,np.floor(time).astype(int)%3]
    for part in pd.read_csv(path,chunksize=16000,dtype={c:'float32' for c in cols}):
        x=pd.concat([carry,part],ignore_index=True)
        tail=x.vehicle_id==x.vehicle_id.iloc[-1]
        carry=x[tail].copy()
        result=process(x[~tail].reset_index(drop=True))
        assert result[1][0]>last
        last=result[1][-1]
        yield result
    assert fleet.index.get_loc(carry.vehicle_id.iloc[0])>last
    yield process(carry.reset_index(drop=True))

spec=pd.read_csv(DATA/'train_specifications.csv').set_index('vehicle_id').loc[fleet.index]
# Categorical vocabulary learned only on fit trucks.
static=np.column_stack([(spec[c]==v).values for c in spec for v in sorted(spec.loc[split==0,c].unique())])

import torch
import sys
full=False
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(82001)
out=root/'results'
def features(x,u,time,a):
    # Strictly causal, no forward observations in the model.
    ticks=np.arange(len(u))
    dt=np.where(u==np.roll(u,1),time-np.roll(time,1),0.)
    dt[0]=0
    innovations=[]
    values=[time/200,np.log1p(dt),*(a==j for j in range(3))]
    for j,vs in enumerate(GROUP_OF.values()):
        seen=np.ones(len(u),bool) if full else a==j
        last=np.r_[-1,np.maximum.accumulate(np.where(seen,ticks,-1))[:-1]]
        ok=(last>=0)&(u[last]==u)
        age=np.where(ok,time-time[last],0.)
        values.extend([np.log1p(age),ok])
        for v in vs:
            now=x[cols[cols.str.startswith(v+'_')]].to_numpy(dtype=float)
            old=now[last]
            dx=now-old
            mag=np.abs(dx).sum(1)
            total=np.abs(now).sum(1)
            obs=seen&np.isfinite(total)
            valid=obs&ok&np.isfinite(mag)
            rate=mag/np.maximum(age,.01)
            norm=total/np.maximum(time,.01)
            values.extend([obs,np.where(obs,np.log1p(total),0),valid,
                np.where(valid,np.log1p(rate),0),np.where(valid,np.log1p(rate/(1+norm)),0),
                valid&(dx.min(1)<0)])
            prior=last[last]
            usable=valid&(prior>=0)&(u[prior]==u)&np.isfinite(now[prior]).all(1)
            earlier=old-now[prior]
            last_rate=np.abs(earlier).sum(1)/np.maximum(time[last]-time[prior],.01)
            jump=np.log1p(rate)-np.log1p(last_rate)
            reset=valid&(dx.min(1)<0)
            stable=usable&~reset&(earlier.min(1)>=0)
            innovations.extend([stable,np.where(stable,jump,0),np.where(stable,np.abs(jump),0)])
            if now.shape[1]>1:
                # Hellinger distance between successive incremental distributions.
                def mass(v):
                    pos=np.maximum(v,0)
                    return pos/np.maximum(pos.sum(1,keepdims=True),1e-12)
                q=mass(dx)
                b=mass(earlier)
                good=stable&(dx.sum(1)>0)&(earlier.sum(1)>0)
                innovations.extend([good,np.where(good,np.sqrt(.5*((np.sqrt(q)-np.sqrt(b))**2).sum(1)),0),
                                   np.where(good,np.abs(q-b).max(1),0)])
                bins=np.linspace(0,1,now.shape[1])
                values.extend([np.where(obs,(now*bins).sum(1)/(1+total),0),
                    np.where(valid,(dx*bins).sum(1)/(1+mag),0)])
    A=np.stack(values+innovations,axis=1)
    assert np.isfinite(A).all()
    return A.astype('float16')

size=len(pd.read_csv(path,usecols=['vehicle_id']))
units=np.empty(size,np.int32)
gaps=np.empty(size,float)
offset=0
for x,u,time,hit,choices in chunks():
    for j,a in enumerate(choices):
        A=features(x,u,time,a)
        if offset==0 and j==0:
            X=np.empty((size,2,A.shape[1]),np.float16)
            # Verify invisible measurements do not change the features.
            masked=x.copy()
            for gi,g in enumerate(groups):
                masked.loc[a!=gi,g]=-777.
            if not full:
                np.testing.assert_array_equal(A,features(masked,u,time,a))
            np.testing.assert_array_equal(A[:100],features(x.iloc[:100],u[:100],time[:100],a[:100]))
            del masked
        X[offset:offset+len(u),j]=A
    units[offset:offset+len(u)]=u
    gaps[offset:offset+len(u)]=end[u]-time
    offset+=len(u)
assert offset==size
starts=np.searchsorted(units,np.arange(n))
length=np.bincount(units,minlength=n)
assert length.min()>0
print('Visits',size,'features',X.shape[-1],flush=True)
# Estimate feature scales only with fitting visits, sampled for memory.
z=X[::10][split[units[::10]]==0].astype('float32')
mu=z.mean((0,1))
sd=z.std((0,1)).clip(.05)
del z
st=torch.tensor(static,dtype=torch.float32)
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(X.shape[-1],48)
        self.spec=nn.Linear(st.shape[1],12)
        self.gru=nn.GRU(60,48,batch_first=True)
        self.output=nn.Linear(48,1)
    def forward(self,x,s):
        if mode=='matched':
            x[:,:,107:]=0
        a=F.silu(self.input(x))
        b=self.spec(s)[:,None,:].expand(-1,x.shape[1],-1)
        y,_=self.gru(torch.cat([a,b],dim=-1))
        return self.output(y).squeeze(-1)

def batches(select):
    ids=np.flatnonzero(select)
    ids=ids[np.argsort(length[ids],kind='stable')]
    return [ids[i:i+96] for i in range(0,len(ids),96)]
def batch(ids,j):
    t=np.arange(length[ids].max())[None,:]
    real=t<length[ids,None]
    ix=starts[ids,None]+np.minimum(t,length[ids,None]-1)
    xx=torch.from_numpy(((X[ix,j].astype('float32')-mu)/sd).clip(-8,8))
    g=gaps[ix]
    return xx,torch.from_numpy(real),torch.from_numpy(repair[ids,None]&(g>0)&(g<=24)&real),g

train=batches(split==0)
test=batches(split!=0)
saved={}
for mode in ['matched','diagnostic','repeat']:
    torch.manual_seed(84001 if mode=="repeat" else 82001)
    random=np.random.default_rng(82001)
    model=Model()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(12):
        model.train()
        for i in random.permutation(len(train)):
            ids=train[i]
            xx,mask,y,_=batch(ids,(epoch+i)%2)
            logits=model(xx,st[ids])
            loss=F.binary_cross_entropy_with_logits(logits[mask],y[mask].float(),pos_weight=torch.tensor(18.))
            if mode in ('matched','diagnostic','repeat'):
                positive=y.any(1)
                negative=torch.from_numpy(~repair[ids])
                peak=logits.masked_fill(~mask,-100).amax(1)
                early=logits.masked_fill(~y,-100).amax(1)
                # Charge each negative truck for its worst score. Reward one timely alert.
                loss=loss+.45*(F.softplus(peak[negative]).sum()+9*F.softplus(-early[positive]).sum())/len(ids)
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        if epoch in (3,7,11):
            print(mode,epoch+1,flush=True)
    scores=np.full((n,2,4),-1.)
    model.eval()
    with torch.no_grad():
        for ids in test:
            for j in [0,1]:
                xx,mask,y,g=batch(ids,j)
                p=model(xx,st[ids]).sigmoid().numpy()
                for h,keep in enumerate([mask.numpy(),mask.numpy()&repair[ids,None]&(g>=0)&(g<=24),y.numpy(),y.numpy()&(g>=6)]):
                    scores[ids,j,h]=np.where(keep,p,-1.).max(1)
    assert (scores[split!=0,:,0]>=0).all()
    saved[mode]=scores
    np.savez_compressed(out/'predictions'/'exp84_local.npz',**saved)
