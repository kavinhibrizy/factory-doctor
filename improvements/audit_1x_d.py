import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
X = np.load(f'{DATA}/train_vibration.npy').astype(np.float32)
X -= X.mean(1, keepdims=True)
f = F.f1.values; FS=2048
t = np.arange(2048)/FS
def stab(nw):
    L = 2048//nw; w = np.hanning(L)
    cs=[]
    for k in range(nw):
        seg = X[:, k*L:(k+1)*L]; tt = t[k*L:(k+1)*L]
        e = np.exp(-2j*np.pi*f[:,None]*tt[None,:])
        cs.append((seg*w*e).sum(1)*2/w.sum())
    cs=np.array(cs).T
    a=np.abs(cs)
    amp_cv = a.std(1)/a.mean(1)
    coh = np.abs(cs.mean(1))/a.mean(1)   # 1 = perfectly coherent phase
    return amp_cv, coh
ex = pd.read_parquet('cache/F_train.parquet')  # placeholder
for nw in (4,8):
    cv_, coh = stab(nw)
    for name,v in [('amp_cv',cv_),('1-coh',1-coh)]:
        s = tr.label.isin(['healthy','imbalance']).values
        yb = (tr.label=='imbalance').values[s]
        print(f'nw={nw} {name}: AUC imbalance vs healthy overall = {roc_auc_score(yb, -v[s]):.3f}')
        print('   median by class:', pd.Series(v).groupby(tr.label.values).median().round(4).to_dict())
    np.save(f'cache/stab_{nw}.npy', np.c_[cv_, coh])
