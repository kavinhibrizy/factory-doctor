import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
h = (tr.label=='healthy').values
floors = [c for c in F.columns if c.startswith('floor_')]
meta = ['load_pct','power_kw','age_years','temperature_c','machine_type','motor_base','bearing','f1']
def oof_resid(cols, target, mask, model='lgb'):
    X = F.loc[mask, cols].values; yv = F.loc[mask, target].values
    pred = np.zeros(len(yv))
    for a,b in KFold(5, shuffle=True, random_state=0).split(X):
        if model=='lgb':
            m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30, verbose=-1).fit(X[a], yv[a])
        else:
            m = Ridge(1.0).fit(X[a], yv[a])
        pred[b] = m.predict(X[b])
    return yv - pred
tgt = 'ls1.0_log'
print('raw std healthy 1X:', F.loc[h,tgt].std().round(3))
for name, cols in [('meta', meta), ('meta+floors', meta+floors), ('meta+floors+2x3x', meta+floors+['ls2.0_log','ls3.0_log']),
                   ('meta+floors+2x3x+hum+tones', meta+floors+['ls2.0_log','ls3.0_log','hum50_log','hum100_log','tone0_rel','tone0_order','resid_log_rms','log_rms'])]:
    for mdl in ['ridge','lgb']:
        r = oof_resid(cols, tgt, h, mdl)
        print(f'{name:32s} {mdl:5s} resid std = {r.std():.3f}')
# per group
r = oof_resid(meta+floors+['ls2.0_log','ls3.0_log'], tgt, h)
g = tr.loc[h,'machine_type']+'/'+tr.loc[h,'sensor_mount']
print(pd.Series(r).groupby(g.values).std().round(3))
# residual distribution shape: is it gaussian?
from scipy import stats
print('resid kurtosis', stats.kurtosis(r).round(2), 'skew', stats.skew(r).round(2))
