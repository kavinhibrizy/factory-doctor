"""Cheap blend experiments on cached OOFs, every candidate scored with the SAME nested per-class offsets as thresh.py
(tune offsets on 4 outer folds, score the 5th). Baseline = v5 recipe (equal LGB/XGB/MLP mean + offsets) = 0.97196."""
import itertools
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from tune import y

f1 = lambda yy, L: f1_score(yy, L.argmax(1), average='macro')
OUT = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))
GRID = np.linspace(-1, 1, 41)


def tune(L, yy, iters=3):
    w = np.zeros(5)
    for _ in range(iters):
        for k in range(5):
            best = (-1, 0)
            for g in GRID:
                w2 = w.copy(); w2[k] = g; s = f1(yy, L + w2)
                if s > best[0] + 1e-9: best = (s, g)
            w[k] = best[1]
    return w


def nested(L):
    """L = log-score matrix. Returns per-row corrected predictions (each row predicted with offsets tuned elsewhere)."""
    pred = np.zeros(len(y), int)
    for a, b in OUT:
        pred[b] = (L[b] + tune(L[a], y[a])).argmax(1)
    return pred


ld = lambda n: np.load(f'cache/{n}.npy')
lg = lambda P: np.log(P + 1e-9)
M = {'lgb': ld('oof_v2ms_lgb'), 'xgb': ld('oof_v2ms_xgb'), 'mlp': ld('oof_v2ms_mlp')}
X = {n: ld(f'oof_x_{n}') for n in ('lgb_balanced', 'lgb_deep', 'catboost', 'synth_imb_w0.5', 'synth_both_w0.5')}
X['nr_soft'] = ld('oof_nr_soft')

cands = {'v5 (mean lgb/xgb/mlp)': lg((M['lgb'] + M['xgb'] + M['mlp']) / 3),
         'geo-mean lgb/xgb/mlp': (lg(M['lgb']) + lg(M['xgb']) + lg(M['mlp'])) / 3}
for wl, wx, wm in [(.5, .25, .25), (.25, .5, .25), (.25, .25, .5), (.4, .2, .4), (.2, .4, .4), (.4, .4, .2), (.5, 0, .5), (0, .5, .5)]:
    cands[f'w lgb{wl}/xgb{wx}/mlp{wm}'] = lg(wl * M['lgb'] + wx * M['xgb'] + wm * M['mlp'])
base3 = (M['lgb'] + M['xgb'] + M['mlp']) / 3
for n, P in X.items():
    for w in (0.15, 0.3):
        cands[f'v5 + {w} {n}'] = lg((1 - w) * base3 + w * P)

res = {}
for name, L in cands.items():
    p = nested(L); res[name] = p
    fold = [f1_score(y[b], p[b], average='macro') for _, b in OUT]
    print(f'{name:34s} nested F1={np.mean(fold):.5f}  raw argmax={f1(y, L):.5f}', flush=True)
np.save('cache/blend2_preds.npy', np.array([res[k] for k in cands])); np.save('cache/blend2_names.npy', np.array(list(cands)))
