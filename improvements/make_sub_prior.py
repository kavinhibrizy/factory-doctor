"""Experimental: shift per-class offsets until the TEST predicted class shares match the train priors
(assumes train and test were split at random from the same pool). Bigger bet than make_sub.py."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from fd_lib import DATA
tr = pd.read_csv(f'{DATA}/train_machines.csv'); C = np.array(sorted(tr.label.unique())); y = np.searchsorted(C, tr.label)
prior = np.bincount(y, minlength=5) / len(y)
T = np.load('cache/test_ens_v2ms.npy'); P = np.load('cache/oof_ens_v2ms.npy')
w = np.zeros(5)
for _ in range(300):
    share = np.bincount((np.log(T + 1e-9) + w).argmax(1), minlength=5) / len(T)
    w += 0.5 * (np.log(prior) - np.log(share + 1e-9))
    w -= w.mean()
share = np.bincount((np.log(T + 1e-9) + w).argmax(1), minlength=5) / len(T)
print('offsets', dict(zip(C, w.round(2)))); print('test shares', dict(zip(C, share.round(4)))); print('prior', dict(zip(C, prior.round(4))))
print('same offsets on OOF: F1', round(f1_score(y, (np.log(P + 1e-9) + w).argmax(1), average='macro'), 5), 'vs raw', round(f1_score(y, P.argmax(1), average='macro'), 5))
test = pd.read_csv(f'{DATA}/test_machines.csv')
sub = pd.DataFrame({'id': test.id, 'label': C[(np.log(T + 1e-9) + w).argmax(1)]}); sub.to_csv('submission_v4_priormatch.csv', index=False)
old = pd.read_csv('../submissions/submission(2).csv'); ch = old.label.values != sub.label.values
print('rows changed vs submission(2):', ch.sum()); print(pd.Series([f'{a}->{b}' for a, b in zip(old.label[ch], sub.label[ch])]).value_counts().head(8).to_string())
