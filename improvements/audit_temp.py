import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
oof = np.load('cache/oof_ens_v2ms.npy'); C = np.array(sorted(tr.label.unique())); pred = C[oof.argmax(1)]
lab = tr.label.values; h = lab == 'healthy'
M = pd.get_dummies(tr[['machine_type','sensor_mount','bearing_model']]).astype(float)
M['load']=tr.load_pct; M['kw']=np.log(tr.power_kw); M['rpm']=tr.rpm; M['age']=tr.age_years
for name, cols in [('meta', list(M.columns))]:
    X = M.values; t = tr.temperature_c.values
    print('raw healthy temp std', t[h].std().round(2))
    lin = LinearRegression().fit(X[h], t[h]); r = t - lin.predict(X)
    print('linear resid std healthy', r[h].std().round(2), '| coef load', round(lin.coef_[list(M.columns).index('load')],3))
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, verbose=-1).fit(X[h], t[h]); r2 = t - m.predict(X)
    print('lgb resid std healthy (in-sample)', r2[h].std().round(2))
ex = r
print(pd.Series(ex).groupby(lab).describe().round(2))
miss = (lab=='bearing_fault')&(pred=='healthy'); hh = h&(pred=='healthy')
z = miss|hh
print('AUC temp-excess: missed bearing vs healthy =', round(roc_auc_score(miss[z], ex[z]),3), '| raw temp', round(roc_auc_score(miss[z], tr.temperature_c.values[z]),3))
z2 = (lab=='bearing_fault')|h
print('AUC temp-excess: all bearing vs healthy =', round(roc_auc_score((lab=='bearing_fault')[z2], ex[z2]),3))
print('missed bearing temp-excess quantiles', np.percentile(ex[miss],[10,25,50,75,90]).round(2))
print('healthy temp-excess quantiles', np.percentile(ex[h],[50,75,90,95,99]).round(2))
