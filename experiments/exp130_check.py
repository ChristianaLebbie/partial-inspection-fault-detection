from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def read(k):
    return pd.read_csv(root/'results'/f'exp130_{k}.csv')
keys=['split','panel']
a=read('summary').set_index(keys)
assert len(a)==8 and len(read('masks'))==24
for k in ['stages','continuous','masks']:
    df=read(k)
    cols=[c for c in a.columns if c in df and c!='rate']
    pd.testing.assert_frame_equal(df.groupby(keys)[cols].sum(),a[cols],check_dtype=False)
assert (a.only7+a.only12+a.both==a.switched).all()
assert (a.switch_tp-a.base_tp==a.rescued-a.missed).all()
assert (a.switch_fp-a.base_fp==a.added-a.cleared).all()
assert (a.net==a.rescued+a.cleared-a.missed-a.added).all()
assert (a.missed<=a.exposed_tp).all()
assert (read('onset').groupby(keys).first_switch.sum()==read('engines').set_index(keys).triggered).all()
s=read('sensitivity')
assert len(s)==120
cols=['rescued','missed','added','cleared','exposed_tp']
assert (s[s.q==.99].groupby(keys)[cols].sum()==a[cols]).all().all()
d=read('continuous')
matched=[]
for split in ('complete','test'):
    v=d[d.split==split].pivot(index='life',columns='panel',values='rate')
    for pair in [('fd001','fd003'),('fd002','fd004')]:
        z=v[list(pair)].dropna()
        for title,g in [('shared',z),('near',z[z.index<=30]),('early',z[z.index>100])]:
            matched.append(dict(split=split,pair='-'.join(pair),period=title,cycles=len(g),
                first=g.iloc[:,0].mean(),second=g.iloc[:,1].mean(),difference=g.diff(axis=1).iloc[:,1].mean()))
print(pd.DataFrame(matched).round(4))
pd.DataFrame(matched).to_csv(root/'results/exp130_matched.csv',index=False)
navy,blue,light='#103356','#226db0','#90bde0'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'text.color':navy,'axes.labelcolor':navy,'font.size':10})
fig,axes=plt.subplots(2,2,figsize=(12,8))
fig.subplots_adjust(top=.85,bottom=.13,hspace=.55,wspace=.24)
fig.suptitle('Sensor switching without priority  |  Experiment 130',fontsize=18,weight='bold',y=.97)
def bars(ax,labels,vals):
    for j,(name,x) in enumerate(vals.items()):
        b=ax.bar(np.arange(len(labels))+.36*(j-.5),x,.36,label=name,color=[navy,light][j])
        ax.bar_label(b,fmt='%.2f' if ax==axes[0,0] else '%d',fontsize=9)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(0,ax.get_ylim()[1]*1.23)
    ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
ax=axes[0,0]
bars(ax,['FD001','FD002','FD003','FD004'],{k:100*a.loc[k].rate for k in ['complete','test']})
ax.set_title('A   Visits switched (%)',loc='left')
ax=axes[0,1]
for name,c,style in [('fd003',navy,'-'),('fd004',blue,'--'),('fd002',light,':'),('fd001','#555555','-.')]:
    v=read('stages').query("split=='complete' and panel==@name").sort_values('band',ascending=False)
    ax.plot(['>100','61-100','31-60','16-30','1-15','0'],100*v.rate,label=name.upper(),color=c,ls=style,marker='.')
ax.legend(ncol=2,frameon=False,fontsize=8)
ax.set_title('B   Complete histories by cycles remaining (%)',loc='left')
ax=axes[1,0]
v=a.loc['complete'].iloc[2:]
base=0
for key,label,c in [('both','Both',navy),('only7','7 only',blue),('only12','12 only',light)]:
    size=100*v[key]/v.switched
    ax.barh(['FD003','FD004'],size,left=base,color=c,label=label,height=.45)
    base=base+size
ax.legend(ncol=3,loc='upper center',frameon=False,fontsize=9)
ax.set_ylim(-.55,1.9)
ax.set_title('C   Trigger mix in 12-visit windows (%)',loc='left')
ax=axes[1,1]
v=a.loc['test'].iloc[2:]
bars(ax,['FD003 test','FD004 test'],{'Faults recovered':v.rescued,'New false alarms':v.added})
ax.set_title('D   Changed diagnoses across three schedules',loc='left')
fig.text(.08,.045,'No new misses observed. The regular model detected no positive visits in the switched subset. FD002 complete is development data.',fontsize=10)
for ext in ['png','pdf']:
    fig.savefig(root/'validation'/f'exp130.{ext}',dpi=160)
fig.savefig(root/'results/predictions/exp130_preview.png',dpi=52)
