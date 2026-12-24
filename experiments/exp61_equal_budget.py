"""Retrospective ROC interpolation only. Test-label cutoffs cannot be deployed."""
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1] / 'results'
rows = []
for seed in range(6100, 6110):
    stem = f'exp61_ai4i_seed{seed}'
    original = pd.read_csv(base / (stem + '.csv')).set_index('method')
    with np.load(base / 'predictions' / (stem + '.npz')) as z:
        normal = z['y'] == 0
        hidden, visible = z['hidden'], z['visible']
        for j, method in enumerate(z['methods']):
            score = z['scores'][:, j]
            assert np.isfinite(score).all()
            assert np.isclose(z['alarm'][hidden,j].mean(), original.loc[method,'hidden'])
            for budget in (.5, 1., 1.5):
                target = normal.sum() * budget / 100
                cutoff = np.sort(score[normal])[::-1][int(target)]
                above, tied = score > cutoff, score == cutoff
                fraction = (target - above[normal].sum()) / tied[normal].sum()
                assert 0 <= fraction <= 1
                alarm = above + fraction * tied
                assert np.isclose(alarm[normal].sum(), target)
                rows.append(dict(seed=seed, method=method, FA_per100=budget,
                                 hidden=alarm[hidden].mean(), visible=alarm[visible].mean(),
                                 recall=alarm[~normal].mean(),
                                 hidden_hits=alarm[hidden].sum(), visible_hits=alarm[visible].sum(),
                                 other_faults=int((~normal & ~hidden & ~visible).sum())))
df = pd.DataFrame(rows)
df.to_csv(base / 'exp61_equal_budget.csv', index=False)
print(df.groupby(['FA_per100','method'])[['hidden','visible','recall']].mean().round(5))
for metric in ['hidden','visible']:
    wide = df.pivot(index=['FA_per100','seed'], columns='method', values=metric)
    print(metric, (wide.protected > wide['stack']).groupby(level=0).sum())

# Upper envelope of expected detected faults, with one hidden hit worth 1
# and a visible hit worth r. Unclassified faults receive zero weight.
frontier = []
for budget, group in df.groupby('FA_per100'):
    counts = group.groupby('method')[['hidden_hits','visible_hits']].mean()
    for method, (h, v) in counts.iterrows():
        lo, hi = 0., np.inf
        for bh, bv in counts.to_numpy():
            if v > bv:
                lo = max(lo, (bh-h)/(v-bv))
            elif v < bv:
                hi = min(hi, (bh-h)/(v-bv))
            elif bh > h:
                hi = -1
        if lo <= hi:
            frontier.append(dict(FA_per100=budget, method=method,
                                 min_visible_cost=lo, max_visible_cost=hi))
print('Unclassified faults per seed:', df.other_faults.unique())
out = pd.DataFrame(frontier)
print(out)
out.to_csv(base / 'exp61_cost_frontier.csv', index=False)
