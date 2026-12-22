"""Pseudo-labelling, evaluated honestly.
Per outer fold:
  stage 1: LightGBM on the training fold only -> predicts validation fold and test.
  stage 2: retrain on training fold + confidently predicted UNLABELLED rows, then predict the validation fold.
The validation fold plays the role of the real test set: its own labels are never used, but its signals
may be pseudo-labelled (exactly what we would do with the real test set). Pseudo-labels come only from a
model trained on the training fold.
Variants: which unlabelled pool (test only / test + val) and confidence threshold.
"""
import time, json
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from fd_lib import add_expected, DATA

PARAMS = dict(objective='multiclass', num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
              feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3, verbose=-1,
              num_threads=6, seed=1)
VARIANTS = {'test_95': ('test', .95), 'test_99': ('test', .99), 'both_95': ('both', .95), 'both_99': ('both', .99),
            'both_90': ('both', .90)}

train = pd.read_csv(f'{DATA}/train_machines.csv'); test = pd.read_csv(f'{DATA}/test_machines.csv')
F_tr = pd.read_parquet('cache/F_train.parquet'); F_te = pd.read_parquet('cache/F_test.parquet')
CLASSES = np.array(sorted(train.label.unique())); y = np.searchsorted(CLASSES, train.label)
healthy = (train.label == 'healthy').values
both = pd.concat([F_tr, F_te], ignore_index=True)
oof = {k: np.zeros((len(train), 5)) for k in ['base'] + list(VARIANTS)}
info = {k: [] for k in VARIANTS}
t0 = time.time()
for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(F_tr, y)):
    fit_mask = np.zeros(len(train), bool); fit_mask[tr] = True
    G = add_expected(both, np.concatenate([fit_mask & healthy, np.zeros(len(test), bool)])).astype(np.float32)
    Gtr, Gte = G.iloc[:len(train)].reset_index(drop=True), G.iloc[len(train):].reset_index(drop=True)
    m1 = lgb.train(PARAMS, lgb.Dataset(Gtr.iloc[tr], y[tr]), 700)
    p_va, p_te = m1.predict(Gtr.iloc[va]), m1.predict(Gte)
    oof['base'][va] = p_va
    print(f'fold {fold} base F1={f1_score(y[va], p_va.argmax(1), average="macro"):.4f} {time.time()-t0:.0f}s', flush=True)
    for name, (pool, thr) in VARIANTS.items():
        Xs, ys = [Gtr.iloc[tr]], [y[tr]]
        sel_te = p_te.max(1) >= thr
        Xs.append(Gte[sel_te]); ys.append(p_te[sel_te].argmax(1))
        n_va = 0
        if pool == 'both':
            sel_va = p_va.max(1) >= thr; n_va = int(sel_va.sum())
            Xs.append(Gtr.iloc[va][sel_va]); ys.append(p_va[sel_va].argmax(1))
        m2 = lgb.train(PARAMS, lgb.Dataset(pd.concat(Xs), np.concatenate(ys)), 700)
        oof[name][va] = m2.predict(Gtr.iloc[va])
        info[name].append((int(sel_te.sum()), n_va))
        print(f'   {name:8s} +test={sel_te.sum()} +val={n_va}  F1={f1_score(y[va], oof[name][va].argmax(1), average="macro"):.4f}  {time.time()-t0:.0f}s', flush=True)
res = {k: dict(f1=round(f1_score(y, v.argmax(1), average='macro'), 5), errors=int((v.argmax(1) != y).sum())) for k, v in oof.items()}
for k, v in oof.items():
    np.save(f'cache/oof_pl_{k}.npy', v)
print(json.dumps(res, indent=1)); print(json.dumps(info))
