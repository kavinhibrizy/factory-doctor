"""Per-class probability multipliers tuned for macro-F1, evaluated honestly: tune on 4 folds' OOF, score on the 5th."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); C=np.array(sorted(tr.label.unique())); y=np.searchsorted(C,tr.label)
P = np.load(sys.argv[1])
def tune(P, y, iters=3):
    w = np.zeros(5); grid = np.linspace(-1, 1, 41)
    for _ in range(iters):
        for k in range(5):
            best = (-1, 0)
            for g in grid:
                w2 = w.copy(); w2[k] = g
                s = f1_score(y, (np.log(P + 1e-9) + w2).argmax(1), average='macro')
                if s > best[0] + 1e-9: best = (s, g)
            w[k] = best[1]
    return w
base, tuned = [], []
for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(P, y):
    w = tune(P[a], y[a])
    base.append(f1_score(y[b], P[b].argmax(1), average='macro'))
    tuned.append(f1_score(y[b], (np.log(P[b] + 1e-9) + w).argmax(1), average='macro'))
    print('w', dict(zip(C, w.round(2))), f'base {base[-1]:.4f} tuned {tuned[-1]:.4f}')
print(f'mean base {np.mean(base):.5f}  tuned {np.mean(tuned):.5f}  gain {np.mean(tuned)-np.mean(base):+.5f}')
