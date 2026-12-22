import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LinearRegression
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
st = np.load('cache/stab_8.npy'); amp_cv = st[:,0]
lf=np.log(F.f1); cols=[c for c in F.columns if c.startswith('floor_')]
Xd = np.c_[lf, F.load_pct/100, pd.get_dummies(tr.machine_type).values, F.motor_base, F[cols].values, F['ls2.0_log']]
s = (tr.label=='healthy').values
ex = F['ls1.0_log'] - LinearRegression().fit(Xd[s], F['ls1.0_log'][s]).predict(Xd)
# noise-normalised instability: amp_cv * 1X amplitude / local floor near 1X
snr1 = np.expm1(F['o1.0_snr'])  # amp/floor
norm_cv = amp_cv * snr1
for lo,hi in [(0.0,0.3),(0.2,0.5),(0.3,0.7)]:
    z = ((tr.label=='healthy')|(tr.label=='imbalance')).values & (ex>lo).values & (ex<hi).values
    yb=(tr.label=='imbalance').values[z]
    print(f'excess {lo}-{hi}: n_h={(~yb).sum()} n_i={yb.sum()} | AUC amp_cv={roc_auc_score(yb,-amp_cv[z]):.3f} | AUC norm_cv={roc_auc_score(yb,-norm_cv[z]):.3f} | AUC excess={roc_auc_score(yb,ex[z]):.3f}')
