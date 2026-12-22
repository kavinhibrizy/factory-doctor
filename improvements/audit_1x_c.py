import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
oof = np.load('cache/oof_lgb_base.npy'); C = np.array(sorted(tr.label.unique())); pred = C[oof.argmax(1)]
F['lab']=tr.label.values; F['pred']=pred
lf = np.log(F.f1)
for lab in ['healthy','imbalance','misalignment']:
    s = F.lab==lab
    X = np.c_[lf[s], F.load_pct[s]/100, pd.get_dummies(tr.machine_type[s]).values, F.motor_base[s], F[[c for c in F.columns if c.startswith('floor_')]][s].values]
    m = LinearRegression().fit(X, F['ls1.0_log'][s])
    print(f'{lab:13s} slope log1X vs log f = {m.coef_[0]:.2f}, load = {m.coef_[1]:.2f}, resid std = {np.std(F["ls1.0_log"][s]-m.predict(X)):.3f}')
# confusion detail healthy <-> imbalance
for a,b in [('imbalance','healthy'),('healthy','imbalance'),('bearing_fault','healthy')]:
    s=(F.lab==a)&(F.pred==b); print(f'{a}->{b}: {s.sum()}')
print(pd.crosstab(F.lab, F.pred))
# excess_x1 like quantity: compare healthy vs imbalance distribution overlap using healthy-fitted model
s = F.lab=='healthy'
cols=[c for c in F.columns if c.startswith('floor_')]
def X_(mask): return np.c_[lf[mask], F.load_pct[mask]/100, pd.get_dummies(tr.machine_type).values[mask], F.motor_base[mask], F[cols][mask].values, F['ls2.0_log'][mask]]
m = LinearRegression().fit(X_(s), F['ls1.0_log'][s])
ex = F['ls1.0_log'] - m.predict(X_(np.ones(len(F),bool)))
F['ex']=ex
print(F.groupby('lab').ex.describe().round(2))
print('imbalance excess quantiles', np.percentile(ex[F.lab=='imbalance'],[1,5,10,25,50]).round(2))
print('healthy excess quantiles', np.percentile(ex[F.lab=='healthy'],[50,75,90,95,99]).round(2))
