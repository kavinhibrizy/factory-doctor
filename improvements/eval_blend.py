"""Is a candidate model worth adding? Blend it into the v2 multi-seed ensemble OOF at several weights and test
the gain with (a) per-fold deltas and (b) a paired bootstrap over rows (1000x).
Usage: python eval_blend.py name [name ...]   (reads cache/oof_x_<name>.npy)"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from tune import FOLDS, y

BASE = np.load('cache/oof_ens_v2ms.npy')
VA = [va for *_, va in FOLDS]
f1 = lambda yy, p: f1_score(yy, p.argmax(1), average='macro')
rng = np.random.default_rng(0)
BOOT = [rng.integers(0, len(y), len(y)) for _ in range(1000)]


def report(tag, P):
    d_fold = [f1(y[v], P[v]) - f1(y[v], BASE[v]) for v in VA]
    d = f1(y, P) - f1(y, BASE)
    bd = np.array([f1(y[b], P[b]) - f1(y[b], BASE[b]) for b in BOOT[:300]])
    print(f'  {tag:22s} F1={f1(y, P):.5f} delta={d:+.5f}  folds+={sum(x > 0 for x in d_fold)}/5  '
          f'P(gain>0)={np.mean(bd > 0):.2f}  95%CI=[{np.percentile(bd, 2.5):+.4f},{np.percentile(bd, 97.5):+.4f}]', flush=True)
    return d


print(f'base v2 multi-seed ensemble F1={f1(y, BASE):.5f}')
for name in sys.argv[1:]:
    X = np.load(f'cache/oof_x_{name}.npy') if not name.startswith('cache/') else np.load(name)
    print(f'{name}: alone F1={f1(y, X):.5f}')
    for w in (0.15, 0.25, 0.4):
        report(f'blend w={w}', (1 - w) * BASE + w * X)
