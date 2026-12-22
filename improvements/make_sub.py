"""Candidate submission: multi-seed v2 ensemble + per-class log-prob offsets tuned on the full OOF."""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from fd_lib import DATA
exec(open('thresh.py').read().split('base, tuned')[0].replace('P = np.load(sys.argv[1])', ''))
P = np.load('cache/oof_ens_v2ms.npy'); T = np.load('cache/test_ens_v2ms.npy')
w = tune(P, y)
print('offsets', dict(zip(C, w.round(2))))
print('OOF F1 raw', round(f1_score(y, P.argmax(1), average='macro'), 5), '-> with offsets', round(f1_score(y, (np.log(P + 1e-9) + w).argmax(1), average='macro'), 5), '(in-sample, optimistic)')
test = pd.read_csv(f'{DATA}/test_machines.csv'); sample = pd.read_csv(f'{DATA}/sample_submission.csv')
lab = C[(np.log(T + 1e-9) + w).argmax(1)]
sub = pd.DataFrame({'id': test.id, 'label': lab})
assert list(sub.columns) == ['id', 'label'] and len(sub) == 10000 and sub.id.is_unique and set(sub.id) == set(sample.id) and sub.label.isin(C).all()
sub.to_csv('submission_v3_ens_thresh.csv', index=False)
old = pd.read_csv('../submissions/submission(2).csv')
ch = old.label.values != sub.label.values
print('rows changed vs submission(2):', ch.sum())
print(pd.Series([f'{a}->{b}' for a, b in zip(old.label[ch], sub.label[ch])]).value_counts().to_string())
print(pd.DataFrame({'train_prior': pd.Series(C[y]).value_counts(normalize=True), 'old': old.label.value_counts(normalize=True), 'new': sub.label.value_counts(normalize=True)}).round(4))
