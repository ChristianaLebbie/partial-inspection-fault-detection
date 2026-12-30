from pathlib import Path
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'exp139_results.csv')
b=pd.read_csv(r/'exp138_results.csv').set_index(['cohort','condition','method'])
assert len(a)==42 and not a.duplicated(['cohort','condition','method']).any()
assert not a.lost.any()
for (cohort,cond),t in a.groupby(['cohort','condition']):
    t=t.set_index('method')
    assert (t.tp==t.loc['retain','tp']+t.recovered).all()
    assert (t.fp==t.loc['retain','fp']+t.added).all()
    assert (t.engines_helped<=t.recovered).all()
    if cohort!='new_schedule':
        for name in ['retain','guard_exclude','guard_replace']:
            for col in ['tp','fp','negatives','positives']:
                assert t.loc[name,col]==b.loc[(cohort,cond,name),col]
    for col in ['tp','fp']:
        assert t.loc[['agreement'+str(i) for i in range(1,5)],col].is_monotonic_decreasing
    print(cohort,cond, 'remaining allowance',t.loc['retain','negatives']//100-t.loc['retain','fp'])
    print(t.assign(rate=t.fp*100/t.negatives)[['recovered','added','rate']].round(4).to_string())

