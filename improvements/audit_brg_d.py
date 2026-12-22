import numpy as np, pandas as pd, time
from sklearn.metrics import roc_auc_score
from fd_lib import DATA, bearings
from det_comb import comb_features
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
X = np.load(f'{DATA}/train_vibration.npy').astype(np.float32)
oof = np.load('cache/oof_lgb_base.npy'); C = np.array(sorted(tr.label.unique())); pred = C[oof.argmax(1)]
m = tr.merge(bearings,on='bearing_model',how='left'); orders=m[['bpfo_order','bpfi_order','bsf_order','ftf_order']].values
lab=tr.label.values; mb=(tr.sensor_mount=='motor_base').values
miss=(lab=='bearing_fault')&(pred=='healthy'); hh=(lab=='healthy')&(pred=='healthy')
idx=np.where((miss|hh))[0]
t0=time.time(); D=comb_features(X[idx],F.f1.values[idx],orders[idx]); print(f'{time.time()-t0:.0f}s for {len(idx)}')
for mount,mm in [('motor_base',mb[idx]),('bearing_housing',~mb[idx])]:
    yb=miss[idx][mm]
    for c in ['cmb_bpfo','cmb_bpfi','cmb_bsf','cmb_max']:
        print(mount,c,round(roc_auc_score(yb,D[c].values[mm]),3))
    print(mount,'old e_best_any',round(roc_auc_score(yb,F.e_best_any.values[idx][mm]),3))
