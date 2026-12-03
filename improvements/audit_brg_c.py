import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet').fillna(0)
oof = np.load('cache/oof_lgb_base.npy'); C = np.array(sorted(tr.label.unique())); pred = C[oof.argmax(1)]
lab=tr.label.values
miss = (lab=='bearing_fault')&(pred=='healthy')
hh = (lab=='healthy')&(pred=='healthy')
F['temperature_c']=tr.temperature_c.values
res=[]
for mount in ['motor_base','bearing_housing']:
    mm = (tr.sensor_mount==mount).values
    a, b = miss&mm, hh&mm
    z = a|b; yb = a[z]
    for c in F.columns:
        v=F[c].values[z]
        if np.std(v)==0: continue
        auc=roc_auc_score(yb,v); res.append((mount,c,max(auc,1-auc),auc))
r=pd.DataFrame(res,columns=['mount','feat','sep','auc']).sort_values('sep',ascending=False)
for mount in ['motor_base','bearing_housing']:
    print(mount, 'n_miss=',(miss&(tr.sensor_mount==mount).values).sum()); print(r[r.mount==mount].head(15).to_string(index=False))
