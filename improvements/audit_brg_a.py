import numpy as np, pandas as pd
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
oof = np.load('cache/oof_lgb_base.npy'); C = np.array(sorted(tr.label.unique())); pred = C[oof.argmax(1)]
b = (tr.label=='bearing_fault').values
miss = b & (pred=='healthy'); hit = b & (pred=='bearing_fault')
tr['grp'] = np.where(miss,'miss',np.where(hit,'hit','other'))
d = tr[b]
for col in ['sensor_mount','machine_type','bearing_model']:
    t = pd.crosstab(d[col], d.grp); t['miss_rate']=(t['miss']/t.sum(1)).round(3); print(t, '\n')
print(d.groupby('grp')[['rpm','load_pct','power_kw','age_years','temperature_c']].median())
H = (tr.label=='healthy').values
cols = ['e_best_bpfo','e_best_bpfi','e_best_bsf','e_best_any','burst_count','burst_max_h','e450_kurt','e450_log_rms','kurt','b_bp_kurtosis']
cmp = pd.DataFrame({ 'hit':F[hit][cols].median(), 'miss':F[miss][cols].median(), 'healthy':F[H][cols].median()})
print(cmp.round(3))
# which fault type wins for hits
w = F.loc[hit,['e_best_bpfo','e_best_bpfi','e_best_bsf']].values.argmax(1)
print('hit dominant fault type (bpfo,bpfi,bsf):', np.bincount(w,minlength=3))
print('miss prob of bearing (median):', np.median(oof[miss][:,0]).round(3))
np.save('cache/miss_idx.npy', np.where(miss)[0])
