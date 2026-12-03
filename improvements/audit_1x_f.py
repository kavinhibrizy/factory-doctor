import re, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
h = (tr.label=='healthy').values
bad = re.compile(r'(1\.0|^o1_|_x1|1x|ord_1_|rms|shaft|frac|o0\.5|ls0\.5|r1_|r2_1|r3_1|vs1|_rel|_norm|peak$|^b_peak|crest|kurt|skew|p01|p10|p50|p90|p99|tail|impulse|shape|asym|zcr|ratio|vs_1x|load_adj|tone|^b_p0|^b_p9|^b_rms|log_rms|ls|^b_ord|^o\d|band|spec_|r0\.5|rband_1$|rband_60|resid_vs|hf_lf|^b_spec|^b_band)')
keep = [c for c in F.columns if not bad.search(c)]
print(len(keep), 'features kept, e.g.', keep[:15])
X = F.loc[h, keep].values; yv = F.loc[h, 'ls1.0_log'].values; pred = np.zeros(len(yv))
for a,b in KFold(5, shuffle=True, random_state=0).split(X):
    m = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=30, colsample_bytree=0.5, verbose=-1).fit(X[a], yv[a])
    pred[b] = m.predict(X[b])
print('healthy 1X resid std with all non-1X features:', np.std(yv-pred).round(3), '(previous best 0.219)')
imp = pd.Series(m.feature_importances_, index=keep).sort_values(ascending=False); print(imp.head(15))
