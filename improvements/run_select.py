from tune import *
imp = sum(fold_importance(k) for k in range(5)).sort_values(ascending=False)
imp.to_csv('cache/feature_importance.csv')
print('top 25 features:'); print((imp / imp.sum()).head(25).round(4).to_string())
print('features with zero gain:', (imp == 0).sum(), '| cumulative 90% of gain reached at', int(((imp.cumsum() / imp.sum()) < 0.9).sum()) + 1)
for K in [100, 200, 300, 450]:
    run_cfg(select=K, tag=f'sel{K}')
