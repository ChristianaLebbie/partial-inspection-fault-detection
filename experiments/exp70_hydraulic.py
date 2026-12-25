"""Exploratory single-rig transfer check. Supply the original UCI 447 ZIP."""
import hashlib
import sys
import zipfile
from pathlib import Path
from exp66_gain import np, pd, policies, fit_predict, XGB
from exp67_policy import prior_choice
from xgboost import XGBClassifier

path = Path(sys.argv[1])
with path.open('rb') as f:
    assert hashlib.file_digest(f, 'sha256').hexdigest() == '24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2'
groups = {0:['PS1','FS1'], 1:['PS1','EPS1','VS1'], 2:['FS1','VS1','TS1']}
cost = np.array([[len(set(b)-set(a)) for b in groups.values()] for a in groups.values()])
with zipfile.ZipFile(path) as z:
    y = (np.loadtxt(z.open('profile.txt'))[:,2] > 0).astype(int)
    def means(s):
        with z.open(s+'.txt') as f:
            return [np.fromstring(line, sep=' ').mean() for line in f]
    data = pd.DataFrame({s:means(s) for s in sorted(set(sum(groups.values(),[])))})
assert len(y)==len(data)==2205 and np.isfinite(data.values).all()
i = np.arange(len(y))
block = i//21
train, target = i[:1323], i[1323:]
cal = target < 1764
test = ~cal
params = dict(XGB,n_jobs=1)
seed = 70001
rows = []
for schedule in ['random','rotation']:
    a = (np.random.default_rng(seed).integers(3,size=len(i)) if schedule=='random'
         else (i+np.random.default_rng(70002).integers(3))%3)
    masks = np.array([data.columns.isin(g) for g in groups.values()])
    x = data.where(masks[a])
    history = x.groupby(block).ffill().groupby(block).shift().add_prefix('last_')
    first = pd.concat([x,history],axis=1)
    views = [pd.concat([data.where(np.tile(masks[j-1]|masks[j-2],(len(i),1))),history],axis=1)
             for j in range(3)]
    label,gain = policies(train,target,first,views,first,a,y,block,cost,seed)
    def router(features):
        model = XGBClassifier(**dict(params,n_estimators=120,max_depth=3,eval_metric='mlogloss'),random_state=seed)
        model.fit(features.iloc[train],label[train])
        assert np.array_equal(model.classes_,np.arange(4))
        p = model.predict_proba(features.iloc[target])[:,:3].copy()
        p[np.arange(len(target)),a[target]] = -1
        return p.argmax(1)
    prior,_ = prior_choice(x,history,groups,train,target,a,cost)
    choices = dict(candidate=router(first), log_gain=gain[:,0], per_sensor=gain[:,1],
                   brier=gain[:,2], coverage=cost[a[target]].argmax(1), prior=prior, no_history=router(x))
    # Exploratory negative control added after the first seven-arm run.
    choices['cheapest'] = np.where(cost==0,999,cost)[a[target]].argmin(1)
    p,_ = fit_predict(first.iloc[train],y[train],first.iloc[target],seed,params)
    pool,_ = fit_predict(pd.concat([v.iloc[train] for v in views]),np.tile(y[train],3),
                         pd.concat([v.iloc[target] for v in views]),seed,params)
    normal = cal & (y[target]==0)
    initial = p > np.quantile(p[normal],.993,method='higher')
    q = int(.008*normal.sum()) - (normal & initial).sum()
    assert 0<=q<(normal & ~initial).sum()
    fault = test & (y[target]==1)
    negative = test & ~fault
    for method,b in choices.items():
        assert (b!=a[target]).all()
        second = pool.reshape(3,-1).T[np.arange(len(target)),3-a[target]-b]
        threshold = np.sort(second[normal & ~initial])[-q-1]
        final = initial | (second>threshold)
        assert not (initial & ~final).any() and (normal & final).sum()<=int(.008*normal.sum())
        added = (fault & final & ~initial).sum()
        readings = cost[a[target],b][test & ~initial].sum()
        row = dict(schedule=schedule,method=method,positives=fault.sum(),negatives=negative.sum(),
                   first_tp=(fault & initial).sum(),first_fp=(negative & initial).sum(),
                   lost_first=(test & initial & ~final).sum(),added_tp=added,readings=readings,
                   yield_1000=1000*added/readings,fp=(negative & final).sum(),
                   fp_per_100=100*final[negative].mean(),recall=final[fault].mean())
        for g in groups:
            subset = fault & (a[target]==g)
            row.update({f'n{g}':subset.sum(),f'tp{g}':final[subset].sum()})
        rows.append(row)
out = pd.DataFrame(rows)
assert len(out)==16 and (out.tp0+out.tp1+out.tp2==out.first_tp+out.added_tp).all()
out.to_csv(Path(__file__).resolve().parents[1]/'results'/'exp70_hydraulic.csv',index=False)
print(out.iloc[:,:13].round(3).to_string(index=False))
