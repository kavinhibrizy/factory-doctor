"""Fast dev loop: LightGBM-only 5-fold CV on the same split as v2 (seed 2026).
Usage: python cv_lgb.py [extra_feature_parquet_prefix ...]
Saves OOF/test probabilities to cache/oof_<tag>.npy and cache/test_<tag>.npy.
"""
import sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from fd_lib import add_expected, DATA

CV_SEED = 2026


def load():
    train = pd.read_csv(f'{DATA}/train_machines.csv')
    test = pd.read_csv(f'{DATA}/test_machines.csv')
    F_tr = pd.read_parquet('cache/F_train.parquet')
    F_te = pd.read_parquet('cache/F_test.parquet')
    return train, test, F_tr, F_te


def run_cv(F_tr, F_te, train, extra_fn=None, tag='lgb_base', params_over=None, rounds=700, verbose=True):
    """extra_fn(G_train, G_test, fit_mask_train) -> (G_train, G_test): per-fold extra features (fit on train fold only)."""
    CLASSES = np.array(sorted(train.label.unique()))
    y = np.searchsorted(CLASSES, train.label)
    healthy = (train.label == 'healthy').values
    params = dict(objective='multiclass', num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
                  feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3, verbose=-1,
                  num_threads=12, seed=1)
    if params_over:
        params.update(params_over)
    oof = np.zeros((len(train), 5))
    tp = np.zeros((len(F_te), 5))
    t0 = time.time()
    both = pd.concat([F_tr, F_te], ignore_index=True)
    for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(F_tr, y)):
        fit_mask = np.zeros(len(train), bool); fit_mask[tr] = True
        ref = np.concatenate([fit_mask & healthy, np.zeros(len(F_te), bool)])
        G = add_expected(both, ref).astype(np.float32)
        Gtr, Gte = G.iloc[:len(train)].reset_index(drop=True), G.iloc[len(train):].reset_index(drop=True)
        if extra_fn is not None:
            Gtr, Gte = extra_fn(Gtr, Gte, fit_mask)
        m = lgb.train(params, lgb.Dataset(Gtr.iloc[tr], y[tr]), rounds)
        oof[va] = m.predict(Gtr.iloc[va])
        tp += m.predict(Gte) / 5
        if verbose:
            print(f'fold {fold}: {f1_score(y[va], oof[va].argmax(1), average="macro"):.4f}  {time.time()-t0:.0f}s', flush=True)
    score = f1_score(y, oof.argmax(1), average='macro')
    print(f'[{tag}] OOF macro-F1 = {score:.5f}  errors = {(oof.argmax(1) != y).sum()}', flush=True)
    np.save(f'cache/oof_{tag}.npy', oof); np.save(f'cache/test_{tag}.npy', tp)
    return oof, tp, score


if __name__ == '__main__':
    train, test, F_tr, F_te = load()
    run_cv(F_tr, F_te, train)
