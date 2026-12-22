"""New model families on the cached per-fold matrices (same split as v2). Each saves OOF + fold-averaged test probs.
Usage: python exp_models.py name [name ...]
"""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from tune import FOLDS, y, BASE, train

imp = pd.read_csv('cache/feature_importance.csv', index_col=0).iloc[:, 0]
TOP150 = list(imp.index[:150])
mount = (train.sensor_mount == 'motor_base').values


def scale(Xtr, *others):
    med = np.nanmedian(Xtr, 0); q1, q3 = np.nanpercentile(Xtr, [25, 75], axis=0)
    iqr = np.where(q3 - q1 > 1e-6, q3 - q1, 1.0)
    f = lambda A: np.clip((np.where(np.isnan(A), med, A) - med) / iqr, -8, 8)
    return [f(Xtr)] + [f(o) for o in others]


def fit_predict(name, Gtr, Gte, tr, va):
    if name == 'lgb_balanced':
        cw = len(tr) / (5 * np.bincount(y[tr]))
        m = lgb.train(BASE, lgb.Dataset(Gtr.iloc[tr], y[tr], weight=cw[y[tr]]), 700)
        return m.predict(Gtr.iloc[va]), m.predict(Gte)
    if name == 'lgb_permount':
        te_mount = Gte['motor_base'].values > 0.5
        pv, pt = np.zeros((len(va), 5)), np.zeros((len(Gte), 5))
        for mv in (False, True):
            s = tr[mount[tr] == mv]
            m = lgb.train(BASE, lgb.Dataset(Gtr.iloc[s], y[s]), 700)
            vm = mount[va] == mv
            pv[vm] = m.predict(Gtr.iloc[va[vm]]); pt[te_mount == mv] = m.predict(Gte[te_mount == mv])
        return pv, pt
    if name == 'extratrees':
        Xtr, Xva, Xte = scale(Gtr.iloc[tr].values, Gtr.iloc[va].values, Gte.values)
        m = ExtraTreesClassifier(600, min_samples_leaf=2, max_features=0.2, n_jobs=12, random_state=0).fit(Xtr, y[tr])
        return m.predict_proba(Xva), m.predict_proba(Xte)
    if name == 'logreg':
        Xtr, Xva, Xte = scale(Gtr.iloc[tr][TOP150].values, Gtr.iloc[va][TOP150].values, Gte[TOP150].values)
        m = LogisticRegression(C=0.3, max_iter=3000).fit(Xtr, y[tr])
        return m.predict_proba(Xva), m.predict_proba(Xte)
    if name == 'lgb_deep':      # different inductive bias: many leaves, slow lr, strong subsampling
        p = dict(BASE, num_leaves=127, min_data_in_leaf=15, learning_rate=0.02, feature_fraction=0.15, lambda_l2=10)
        m = lgb.train(p, lgb.Dataset(Gtr.iloc[tr], y[tr]), 900)
        return m.predict(Gtr.iloc[va]), m.predict(Gte)
    if name == 'catboost':
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6, l2_leaf_reg=3, loss_function='MultiClass',
                               task_type='GPU', verbose=0, random_seed=0)
        m.fit(Gtr.iloc[tr].values, y[tr])
        return m.predict_proba(Gtr.iloc[va].values), m.predict_proba(Gte.values)
    raise ValueError(name)


for name in sys.argv[1:]:
    oof = np.zeros((len(y), 5)); tp = np.zeros((len(FOLDS[0][1]), 5)); t0 = time.time()
    for k, (Gtr, Gte, tr, va) in enumerate(FOLDS):
        pv, pt = fit_predict(name, Gtr, Gte, tr, va)
        oof[va] = pv; tp += pt / 5
    np.save(f'cache/oof_x_{name}.npy', oof); np.save(f'cache/test_x_{name}.npy', tp)
    print(f'{name:14s} OOF F1={f1_score(y, oof.argmax(1), average="macro"):.5f} err={(oof.argmax(1) != y).sum()} ({time.time()-t0:.0f}s)', flush=True)
