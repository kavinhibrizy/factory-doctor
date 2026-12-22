"""Tuning harness on cached per-fold matrices (same split as the GitHub v2 baseline).
run_cfg(params, rounds, feats=None, select=None) -> OOF macro-F1.
  feats : fixed list of columns
  select: int K -> top-K features by gain importance, computed INSIDE each training fold (no leakage)
"""
import time, json, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import f1_score
from fd_lib import DATA

train = pd.read_csv(f'{DATA}/train_machines.csv')
y = np.searchsorted(np.array(sorted(train.label.unique())), train.label)
FOLDS = []
for k in range(5):
    G = pd.read_parquet(f'cache/G_fold{k}.parquet')
    idx = np.load(f'cache/idx_fold{k}.npy'); cut = np.where(idx == -1)[0][0]
    FOLDS.append((G.iloc[:len(train)].reset_index(drop=True), G.iloc[len(train):].reset_index(drop=True), idx[:cut], idx[cut + 1:]))
COLS = list(FOLDS[0][0].columns)
BASE = dict(objective='multiclass', num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
            feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3, verbose=-1, num_threads=8, seed=1)
_imp_cache = {}


def fold_importance(k):
    if k not in _imp_cache:
        Gtr, _, tr, _ = FOLDS[k]
        m = lgb.train(BASE, lgb.Dataset(Gtr.iloc[tr], y[tr]), 700)
        _imp_cache[k] = pd.Series(m.feature_importance('gain'), index=COLS).sort_values(ascending=False)
    return _imp_cache[k]


def run_cfg(over=None, rounds=700, feats=None, select=None, tag=None, save=False):
    params = dict(BASE, **(over or {}))
    oof = np.zeros((len(train), 5)); tp = np.zeros((len(FOLDS[0][1]), 5)); t0 = time.time()
    for k, (Gtr, Gte, tr, va) in enumerate(FOLDS):
        cols = feats if feats is not None else (list(fold_importance(k).index[:select]) if select else COLS)
        m = lgb.train(params, lgb.Dataset(Gtr.iloc[tr][cols], y[tr]), rounds)
        oof[va] = m.predict(Gtr.iloc[va][cols]); tp += m.predict(Gte[cols]) / 5
    s = f1_score(y, oof.argmax(1), average='macro')
    print(f'{tag or json.dumps(over)} rounds={rounds} select={select}: F1={s:.5f} err={(oof.argmax(1) != y).sum()} ({time.time()-t0:.0f}s)', flush=True)
    if save:
        np.save(f'cache/oof_{tag}.npy', oof); np.save(f'cache/test_{tag}.npy', tp)
    return s, oof, tp
