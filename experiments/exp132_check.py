"""Reconcile every replay with Experiment 131 and chart the decision trade-off."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parents[1]
def read(key):
    return pd.read_csv(base/'results'/('exp'+key+'.csv'))
counts=read('132_counts')
d=read('132_changes')
summary=read('132_summary').set_index(['sample','policy'])
ci=read('132_intervals')
keys=['seed','panel','target','stage','kind','mag']
src=read('131_injected')
src['mag']=src.sign*src.magnitude
clean=read('131_clean').assign(kind='clean',mag=0)
src=pd.concat([clean,src],ignore_index=True)
src.stage=src.stage.map({'over100':0,'61-100':1,'31-60':2,'16-30':3,'0-15':4})
assert len(counts)==len(src)==2280 and not counts.duplicated(keys).any()
def match(df):
    return df.set_index(keys).select_dtypes(include="number").reindex(counts.set_index(keys).index,fill_value=0)
ref=match(src)
assert np.array_equal(ref.n,counts.n)
fields=['rescued','lost','added','cleared']
assert np.array_equal(match(d[d.policy=='automatic'])[fields],ref[fields])
assert (d.lost>=d.protected_loss).all() and (d.rescued>=d.restored).all()
assert (d.net==d.rescued+d.cleared-d.lost-d.added).all()
d['sample']=np.where(d.kind=='clean','clean','injected')
metrics=summary.columns.tolist()
pd.testing.assert_frame_equal(d.groupby(['sample','policy'])[metrics].sum(),summary.sort_index())
v=summary.loc['injected']
for row in ci.itertuples():
    assert v.loc['learned',row.metric]-v.loc[row.control,row.metric]==row.gain
by=d[(d.policy=='learned')&(d.kind!='clean')]
print(by.groupby('panel')[metrics].sum().to_string())
print(by.groupby('kind')[metrics].sum().to_string())
print(counts.groupby(counts.kind=='clean')[['n','truth','tp','fp','kept']].sum())
print(v.loc['either'])
print(ci[(ci.control=='either')&(ci.metric=='net')])
fig,ax=plt.subplots(1,2,figsize=(12,5))
fig.subplots_adjust(top=.8,bottom=.22,left=.16,right=.95,wspace=.18)
fig.suptitle('When should a predicted reading replace an observation?',fontsize=16,color='#103356',weight='bold')
names=['Automatic','Equal blend','90/10 blend','Either warning','Symmetric rule','Cautious rule']
w=v.loc[['automatic','equal','fixed','either','symmetric','learned']]
for p,cols,title in zip(ax,[['rescued','lost'],['cleared','added']],['Fault diagnoses','False alarms']):
    for j,k in enumerate(cols):
        bar=p.barh(np.arange(6)+.34*(j-.5),w[k],height=.33,color=['#124578','#94badc'][j],label=k.capitalize())
        p.bar_label(bar,padding=3,fontsize=9)
    p.set_yticks(range(6),names if p==ax[0] else ['']*6)
    p.invert_yaxis()
    p.set_title(title,loc='left')
    p.set_xlim(0,w[cols].max().max()*1.2)
    p.legend(frameon=False,loc='lower right')
    p.spines[['top','right','left']].set_visible(False)
fig.text(.08,.055,'Changes versus retaining the observed reading on 937,446 simulated decisions across 142 test engines. Counts include repeat schedules.',fontsize=10)
for ext in ['pdf','png']:
    fig.savefig(base/'validation'/f'exp132.{ext}',dpi=150)
fig.savefig(base/'results/predictions/exp132_preview.png',dpi=60)
