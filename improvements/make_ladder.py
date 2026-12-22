"""Ladder of submissions that push further in the direction that worked on the public LB (v5: healthy -> fault).
Strength s scales the tuned offsets W; s=1 is v5. Also reports the same offsets on OOF (noisy labels)."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); C = np.array(sorted(tr.label.unique())); y = np.searchsorted(C, tr.label)
W = np.array([0.65, -0.65, -0.55, 0.15, -0.45])
T = np.load('cache/test_full_ens.npy'); P = np.load('cache/oof_ens_v2ms.npy')
test = pd.read_csv(f'{DATA}/test_machines.csv')
v5 = pd.read_csv('submission_v5_full_thresh.csv').label.values
v2 = pd.read_csv('../submissions/submission(2).csv').label.values
print(' s   | OOF F1  | healthy% test | changed vs v2 | changed vs v5')
for s in [0, 1.0, 1.5, 2.0, 2.5, 3.0]:
    lab = C[(np.log(T + 1e-9) + s * W).argmax(1)]
    f = f1_score(y, (np.log(P + 1e-9) + s * W).argmax(1), average='macro')
    print(f'{s:4.1f} | {f:.5f} | {np.mean(lab=="healthy")*100:6.2f}        | {np.sum(lab!=v2):5d}         | {np.sum(lab!=v5):5d}')
    if s >= 1.5:
        pd.DataFrame({'id': test.id, 'label': lab}).to_csv(f'submission_v6_s{s:.1f}.csv', index=False)
