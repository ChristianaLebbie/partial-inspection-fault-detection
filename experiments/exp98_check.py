"""Validate aggregate effects against earlier exports and raw cohort counts."""
from exp91 import np,pd,r
d=pd.read_csv(r/'exp98_tests.csv')
assert len(d)==8 and not d.duplicated(['cohort','metric','control']).any()
assert np.isfinite(d.select_dtypes('number')).all().all()
assert (d.lower<d.upper).all() and (d.drop_min<=d.drop_max).all()
for cohort in ['complete','truncated']:
    complete=cohort=='complete'
    raw=np.loadtxt(r.parent/('data/cmapss/train_FD004.txt' if complete else 'data/exp64_external/test_FD004.txt'))
    counts=np.unique(raw[:,0],return_counts=True)[1]
    final=np.zeros(len(counts)) if complete else np.loadtxt(r.parent/'data/exp64_external/RUL_FD004.txt')
    eligible=((final<=30)&(final+counts-1>30)).sum()
    scores=pd.read_csv(r/'exp94_seeds.csv').query("dataset=='fd004'") if complete else pd.read_csv(r/'exp97_schedules.csv')
    for z in d[d.cohort==cohort].itertuples():
        assert z.engines==(len(counts) if z.metric=='pooled' else eligible)
        if z.metric=='pooled':
            assert abs((scores.full-scores[z.control]).mean()-z.delta)<1e-12
        if z.drop_min>0:
            assert z.positive_drops==z.engines
        if z.metric=='within':
            assert z.drop_min<=z.delta<=z.drop_max
    print(cohort,len(counts),eligible,'verified')
