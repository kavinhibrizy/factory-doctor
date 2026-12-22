import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); C=np.array(sorted(tr.label.unique())); y=np.searchsorted(C,tr.label)
tag=sys.argv[1]; done=np.load(f'cache/done_{tag}.npy'); c=np.load(f'cache/oof_{tag}.npy')[done]; l=np.load('cache/oof_lgb_base.npy')[done]; yy=y[done]
for w in [0,0.2,0.3,0.4,0.5,1.0]:
    p=(1-w)*l+w*c; print(f'w_cnn={w:.1f}: F1={f1_score(yy,p.argmax(1),average="macro"):.4f} err={(p.argmax(1)!=yy).sum()}')
print('CNN confusion (rows=true):', C); print(confusion_matrix(yy,c.argmax(1)))
