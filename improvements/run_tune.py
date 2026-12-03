"""Hyperparameter search for LightGBM on the top-150 features (fast), then best configs confirmed on all features."""
from tune import *
imp = pd.read_csv('cache/feature_importance.csv', index_col=0).iloc[:, 0]
TOP = list(imp.index[:150])
GRID = [
    ('seed2', dict(seed=2), 700), ('seed3', dict(seed=3), 700),            # noise level of the score itself
    ('base150', {}, 700),
    ('lr02_r1200', dict(learning_rate=0.02), 1200),
    ('lr015_r2000', dict(learning_rate=0.015), 2000),
    ('leaves15', dict(num_leaves=15), 1000),
    ('leaves63', dict(num_leaves=63, min_data_in_leaf=20), 500),
    ('mindata80', dict(min_data_in_leaf=80), 800),
    ('ff15', dict(feature_fraction=0.15), 800),
    ('ff50', dict(feature_fraction=0.5), 700),
    ('l2_10', dict(lambda_l2=10), 800),
    ('l1_1', dict(lambda_l1=1), 700),
    ('extra', dict(extra_trees=True), 1200),
    ('depth5', dict(max_depth=5, num_leaves=24), 1000),
    ('mcw', dict(min_sum_hessian_in_leaf=1.0), 700),
    ('pathsmooth', dict(path_smooth=5), 800),
]
res = []
for tag, over, r in GRID:
    s, _, _ = run_cfg(over, r, feats=TOP, tag=tag)
    res.append((s, tag))
print('\nRANKING'); [print(f'{s:.5f} {t}') for s, t in sorted(res, reverse=True)]
