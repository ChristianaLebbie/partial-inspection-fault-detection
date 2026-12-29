"""Verify aggregate identities and draw the preliminary Experiment 131 figure."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def read(k):
    return pd.read_csv(root/'results'/f'exp131_{k}.csv')
c,d,m=map(read,['clean','injected','models'])
k=['seed','target','panel','stage']
assert len(c)==120 and len(d)==2160 and len(m)==6
assert not c.duplicated(k).any() and not d.duplicated(k+['sign','kind','magnitude']).any()
assert (d.corrected==d.rescued+d.cleared).all() and (d.harmed==d.lost+d.added).all()
assert (d.lost<=d.baseline_tp).all() and (c.lost<=c.base_tp).all()
assert (d.clean_tp-d.clean_kept+d.clean_kept_then_lost-d.clean_lost_then_recovered==d.clean_lost_final).all()
assert (d.clean_kept_then_lost<=d.lost).all()
assert (d.clean_lost_then_recovered<=d.rescued).all()
assert (d.merge(c,on=k).eval('n_x + off_n == n_y')).all()
assert (d.found<=d.episodes).all() and (d.episodes<=d.n).all()
assert (d.detected<=d.n).all() and (d.persistent<=d.n).all()
assert (d[d.kind!='intermittent'].merge(c,on=k).eval('n_x == n_y')).all()
assert d.groupby(k+['kind']).n.nunique().max()==1
assert (c.groupby(k[:2]).n.sum()==m.set_index(k[:2]).sort_index().test).all()
assert not d.isna().any().any()
stages=['over100','61-100','31-60','16-30','0-15']
a=c.groupby('stage').sum(numeric_only=True).loc[stages]
b=d.groupby(['kind','magnitude']).sum(numeric_only=True).drop(columns=['panel','seed','sign'])
for col in ['detected','mode','persistent','original']:
    b[col+'_rate']=b[col]/b.n
b['episode_recall']=b.found/b.episodes
b['mean_wait_if_found']=b.delay/b.found
b.to_csv(root/'results/exp131_summary.csv')
print(b[['detected_rate','episode_recall','mean_wait_if_found','corrected','harmed','rescued','lost','added','cleared']].round(4).to_string())
print('Totals',b[['corrected','harmed','rescued','lost','added','cleared','baseline_tp']].sum().to_dict())
print('clean',a[['n','alerts','mode','persistent','abs_error','mode_error']].sum().to_dict())
fig,axs=plt.subplots(2,2,figsize=(12,8))
fig.subplots_adjust(left=.085,right=.97,bottom=.14,top=.85,hspace=.56,wspace=.28)
navy,blue,light='#103356','#226db0','#82b4da'
colors=[navy,blue,light]
fig.suptitle('Can other sensors explain an abnormal reading?',color=navy,fontsize=19,weight='bold',y=.97)
labs=['>100','61–100','31–60','16–30','0–15']
for ax,t in zip(axs.flat,['A   Unaltered readings flagged (%)','B   Corrupted readings detected (%)','C   Detection at 2 SD by degradation stage (%)','D   Changes after replacement at 2 SD']):
    ax.spines[['top','right']].set_visible(False)
    ax.set_title(t,color=navy,loc='left',fontsize=12)
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
ax=axs[0,0]
for col,label,color in zip(['mode','alerts','persistent'],['Mode only','Conditional','Persistent'],colors):
    ax.plot(labs,100*a[col]/a.n,'o-',label=label,color=color)
ax.legend(frameon=False,fontsize=9)
ax.set_xlabel('Remaining cycles')
ax=axs[0,1]
for j,kind in enumerate(['bias','drift','intermittent']):
    g=b.loc[kind]
    ax.plot([1,2,4],100*g.detected_rate,'o-',color=colors[j],label=kind.capitalize())
    v=d[(d.kind==kind)&(d.magnitude==2)].groupby('stage').sum(numeric_only=True).loc[stages]
    axs[1,0].plot(labs,v.detected/v.n*100,marker=['o','s','x'][j],linestyle=['-','--',':'][j],label=kind.capitalize(),color=colors[j])
ax.set_xticks([1,2,4])
ax.set_xlabel('Injected size or drift endpoint (SD)')
ax.legend(frameon=False,fontsize=9)
axs[1,0].set_xlabel('Remaining cycles')
axs[1,0].set_ylim(0,100)
axs[1,0].legend(frameon=False,ncol=3,fontsize=8)
ax=axs[1,1]
v=b.xs(2,level=1)
for j,key in enumerate(['rescued','lost']):
    bars=ax.bar(np.arange(3)+.36*(j-.5),v[key],width=.36,color=colors[j],label=['Recovered faults','New misses'][j])
    ax.bar_label(bars)
ax.set_xticks(range(3),['Bias','Drift','Intermittent'])
ax.set_ylim(0,450)
ax.legend(frameon=False,fontsize=9)
fig.text(.085,.04,'Three inspection schedules, both signs and two target sensors. Counts are repeated decisions. Bias and intermittent recall overlap in B.',fontsize=10,color=navy)
for ext in ['pdf','png']:
    fig.savefig(root/'validation'/f'exp131.{ext}',dpi=155)
fig.savefig(root/'results/predictions/exp131_preview.png',dpi=54)
