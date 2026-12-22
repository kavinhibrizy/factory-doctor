"""Cache the per-fold feature matrices (v2 features + fold-fitted 'excess over healthy') for fast tuning."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from fd_lib import add_expected, DATA
train = pd.read_csv(f'{DATA}/train_machines.csv')
F_tr = pd.read_parquet('cache/F_train.parquet'); F_te = pd.read_parquet('cache/F_test.parquet')
y = np.searchsorted(np.array(sorted(train.label.unique())), train.label)
healthy = (train.label == 'healthy').values
both = pd.concat([F_tr, F_te], ignore_index=True)
for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(F_tr, y)):
    fit_mask = np.zeros(len(train), bool); fit_mask[tr] = True
    G = add_expected(both, np.concatenate([fit_mask & healthy, np.zeros(len(F_te), bool)])).astype(np.float32)
    G.to_parquet(f'cache/G_fold{fold}.parquet'); np.save(f'cache/idx_fold{fold}.npy', np.r_[tr, -1, va])
    print(fold, G.shape, flush=True)
