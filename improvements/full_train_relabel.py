"""Final models on 100% of the training data (the CV models only ever saw 80%).
Same models/params as the v2 ensemble; 'excess over healthy' reference fit on all training healthy rows.
Saves cache/test_full_<model>.npy and cache/test_full_ens.npy.
"""
import time, sys
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from fd_lib import add_expected, meta_matrix, train_mlp, DATA

REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
train = pd.read_csv(f'{DATA}/train_machines.csv'); test = pd.read_csv(f'{DATA}/test_machines.csv')
F_tr = pd.read_parquet('cache/F_train.parquet'); F_te = pd.read_parquet('cache/F_test.parquet')
y = np.searchsorted(np.array(sorted(train.label.unique())), train.label)
TH = float(sys.argv[2]); TAG = sys.argv[3]
P = np.load('cache/oof_ens_v2ms.npy')
sus = (y == 1) & (P[:, 1] < 1 - TH)            # labelled healthy, CV ensemble confident it is a fault
y = y.copy(); y[sus] = P[sus].argmax(1)
print('relabelled healthy->fault:', sus.sum(), np.bincount(y[sus], minlength=5), flush=True)
healthy = (y == 1)
G = add_expected(pd.concat([F_tr, F_te], ignore_index=True), np.concatenate([healthy, np.zeros(len(test), bool)])).astype(np.float32)
Gtr, Gte = G.iloc[:len(train)].reset_index(drop=True), G.iloc[len(train):].reset_index(drop=True)
M_tr, M_te = meta_matrix(train), meta_matrix(test)
tp = {n: np.zeros((len(test), 5)) for n in ['lgb', 'xgb', 'mlp']}
t0 = time.time()
for r in range(REPEATS):
    params = dict(objective='multiclass', num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
                  feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3, verbose=-1,
                  num_threads=12, seed=1 + 17 * r)
    tp['lgb'] += lgb.train(params, lgb.Dataset(Gtr, y), 700).predict(Gte) / REPEATS
    m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.4,
                          reg_lambda=3, min_child_weight=3, tree_method='hist', n_jobs=12, random_state=2 + 17 * r)
    m.fit(Gtr, y); tp['xgb'] += m.predict_proba(Gte) / REPEATS
    runs = [train_mlp(Gtr.values, M_tr, y, [(Gte.values, M_te)], seed=3 * r + s)[0] for s in range(3)]
    tp['mlp'] += np.mean(runs, 0) / REPEATS
    print(f'repeat {r} done {time.time()-t0:.0f}s', flush=True)
for n, v in tp.items():
    np.save(f'cache/test_full_{TAG}_{n}.npy', v)
np.save(f'cache/test_full_{TAG}_ens.npy', sum(tp.values()) / 3)
print('saved', f'{time.time()-t0:.0f}s')
