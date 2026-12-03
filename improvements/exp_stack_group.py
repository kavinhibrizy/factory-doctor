"""(1) Stacking: logistic-regression meta-learner on log-probs of several base models (+ mount/type), evaluated with
a second-level 5-fold CV over the OOF rows. (2) Per-group class offsets (by sensor_mount) vs a single global offset,
both evaluated with nested CV like thresh.py."""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from tune import y, train

f1 = lambda yy, p: f1_score(yy, p.argmax(1), average='macro')
names = ['v2ms_lgb', 'v2ms_xgb', 'v2ms_mlp'] + sys.argv[1:]
mats = [np.load(f'cache/oof_{n}.npy') if n.startswith('v2ms') else np.load(f'cache/oof_x_{n}.npy') for n in names]
BASE = np.load('cache/oof_ens_v2ms.npy')
meta = np.c_[(train.sensor_mount == 'motor_base').values, pd.get_dummies(train.machine_type).values].astype(float)
Z = np.concatenate([np.log(m + 1e-6) for m in mats] + [meta], 1)
outer = list(StratifiedKFold(5, shuffle=True, random_state=7).split(Z, y))

print('base', round(f1(y, BASE), 5))
for C in (0.03, 0.3):
    P = np.zeros_like(BASE)
    for a, b in outer:
        P[b] = LogisticRegression(C=C, max_iter=3000).fit(Z[a], y[a]).predict_proba(Z[b])
    print(f'stack LR C={C} models={names}: F1={f1(y, P):.5f}  folds+={sum(f1(y[b], P[b]) > f1(y[b], BASE[b]) for _, b in outer)}/5', flush=True)
    np.save(f'cache/oof_x_stack_C{C}.npy', P)


def tune(P, yy, iters=3):
    w = np.zeros(5); grid = np.linspace(-1.5, 1.5, 61)
    for _ in range(iters):
        for k in range(5):
            sc = []
            for g in grid:
                w2 = w.copy(); w2[k] = g; sc.append(f1(yy, np.log(P + 1e-9) + w2))
            w[k] = grid[int(np.argmax(sc))]
    return w


grp = (train.sensor_mount == 'motor_base').values
res = {'global': [], 'per_mount': [], 'none': []}
for a, b in outer:
    wg = tune(BASE[a], y[a])
    res['none'].append(f1(y[b], BASE[b]))
    res['global'].append(f1(y[b], np.log(BASE[b] + 1e-9) + wg))
    L = np.log(BASE[b] + 1e-9)
    for g in (False, True):
        ag = a[grp[a] == g]; w = tune(BASE[ag], y[ag]); L[grp[b] == g] += w
    res['per_mount'].append(f1(y[b], L))
for k, v in res.items():
    print(f'offsets {k:10s}: mean F1={np.mean(v):.5f}  per fold={np.round(v, 4).tolist()}')
