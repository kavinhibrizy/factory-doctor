import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet').fillna(0)
oof = np.load('cache/oof_lgb_base.npy'); C = np.array(sorted(tr.label.unique())); pred = C[oof.argmax(1)]
lab = tr.label.values
for true in ['misalignment','looseness']:
    m = lab==true
    print(f'\n== {true}: errors', pd.Series(pred[m]).value_counts().to_dict())
    for col in ['sensor_mount','machine_type']:
        t = pd.crosstab(tr[col][m], pred[m]==true); print((1-t[True]/t.sum(1)).round(3).rename('err_rate').to_dict())
    print('err by 2X near 50/100Hz hum (|2X-50|<2 or |2X-100|<2):')
    near = (np.abs(2*F.f1-50)<2)|(np.abs(2*F.f1-100)<2)|(np.abs(F.f1-50)<2)
    print(pd.crosstab(near[m].values, pred[m]==true, normalize='index').round(3))
# misalignment -> healthy: what separates from healthy
mis = (lab=='misalignment')&(pred=='healthy'); hh=(lab=='healthy')&(pred=='healthy')
z = mis|hh; yb = mis[z]
res = sorted([(max(a:=roc_auc_score(yb,F[c].values[z]),1-a),c) for c in F.columns if F[c].values[z].std()>0], reverse=True)[:12]
print('\nmis->healthy separators:', [(c,round(s,3)) for s,c in res])
print('fan share among mis->healthy:', (tr.machine_type[mis]=='fan').mean().round(2), 'vs all mis', (tr.machine_type[lab=='misalignment']=='fan').mean().round(2))
print('2X near hum among mis->healthy:', near[mis].mean().round(2), 'vs all mis', near[lab=='misalignment'].mean().round(2))
