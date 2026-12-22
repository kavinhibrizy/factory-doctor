"""v2 ensemble (LightGBM + XGBoost + MLP, same params as teammate's notebook(2)) repeated with several
model seeds and averaged. Same CV split (seed 2026) so OOF is comparable to 0.97121.
Saves cache/oof_ens_v2ms.npy, cache/test_ens_v2ms.npy and per-model files.
"""
import time, sys
import numpy as np, pandas as pd
import lightgbm as lgb, xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from fd_lib import add_expected, meta_matrix, train_mlp, DATA

REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
train = pd.read_csv(f'{DATA}/train_machines.csv'); test = pd.read_csv(f'{DATA}/test_machines.csv')
F_tr = pd.read_parquet('cache/F_train.parquet'); F_te = pd.read_parquet('cache/F_test.parquet')
CLASSES = np.array(sorted(train.label.unique())); y = np.searchsorted(CLASSES, train.label)
healthy = (train.label == 'healthy').values
M_tr, M_te = meta_matrix(train), meta_matrix(test)
both = pd.concat([F_tr, F_te], ignore_index=True)
NAMES = ['lgb', 'xgb', 'mlp']
oof = {n: np.zeros((len(train), 5)) for n in NAMES}; tp = {n: np.zeros((len(test), 5)) for n in NAMES}
macro = lambda yt, p: f1_score(yt, p.argmax(1), average='macro')
t0 = time.time()
for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(F_tr, y)):
    fit_mask = np.zeros(len(train), bool); fit_mask[tr] = True
    G = add_expected(both, np.concatenate([fit_mask & healthy, np.zeros(len(test), bool)])).astype(np.float32)
    Gtr, Gte = G.iloc[:len(train)].reset_index(drop=True), G.iloc[len(train):].reset_index(drop=True)
    for r in range(REPEATS):
        params = dict(objective='multiclass', num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
                      feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3, verbose=-1,
                      num_threads=10, seed=1 + 17 * r)
        m = lgb.train(params, lgb.Dataset(Gtr.iloc[tr], y[tr]), 700)
        oof['lgb'][va] += m.predict(Gtr.iloc[va]) / REPEATS; tp['lgb'] += m.predict(Gte) / REPEATS / 5
        m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.4,
                              reg_lambda=3, min_child_weight=3, tree_method='hist', n_jobs=10, random_state=2 + 17 * r)
        m.fit(Gtr.iloc[tr], y[tr])
        oof['xgb'][va] += m.predict_proba(Gtr.iloc[va]) / REPEATS; tp['xgb'] += m.predict_proba(Gte) / REPEATS / 5
        sets = [(Gtr.iloc[va].values, M_tr[va]), (Gte.values, M_te)]
        runs = [train_mlp(Gtr.iloc[tr].values, M_tr[tr], y[tr], sets, seed=3 * r + s) for s in range(3)]
        oof['mlp'][va] += np.mean([q[0] for q in runs], 0) / REPEATS; tp['mlp'] += np.mean([q[1] for q in runs], 0) / REPEATS / 5
        print(f'fold {fold} repeat {r} done {time.time()-t0:.0f}s', flush=True)
    ens = sum(oof[n][va] for n in NAMES) / 3
    print(f'fold {fold} | ' + ' | '.join(f'{n}={macro(y[va], oof[n][va]):.4f}' for n in NAMES) + f' | ENS={macro(y[va], ens):.4f}', flush=True)
ens = sum(oof[n] for n in NAMES) / 3; ens_te = sum(tp[n] for n in NAMES) / 3
for n in NAMES:
    print(f'OOF {n}: {macro(y, oof[n]):.5f}'); np.save(f'cache/oof_v2ms_{n}.npy', oof[n]); np.save(f'cache/test_v2ms_{n}.npy', tp[n])
print(f'OOF ENSEMBLE (teammate single-seed was 0.97121): {macro(y, ens):.5f}  errors={(ens.argmax(1) != y).sum()}')
np.save('cache/oof_ens_v2ms.npy', ens); np.save('cache/test_ens_v2ms.npy', ens_te)
print(f'total {time.time()-t0:.0f}s')
