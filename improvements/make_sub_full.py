"""Submission v5: ensemble trained on 100% of train + per-class offsets tuned on the 5-fold OOF ensemble."""
import numpy as np, pandas as pd
from fd_lib import DATA
C = np.array(['bearing_fault', 'healthy', 'imbalance', 'looseness', 'misalignment'])
W = np.array([0.65, -0.65, -0.55, 0.15, -0.45])      # from make_sub.py (tuned on OOF, nested-CV gain +0.00096)
T = np.load('cache/test_full_ens.npy')
test = pd.read_csv(f'{DATA}/test_machines.csv'); sample = pd.read_csv(f'{DATA}/sample_submission.csv')
for name, P, w in [('submission_v5_full.csv', T, np.zeros(5)), ('submission_v5_full_thresh.csv', T, W)]:
    sub = pd.DataFrame({'id': test.id, 'label': C[(np.log(P + 1e-9) + w).argmax(1)]})
    assert len(sub) == 10000 and sub.id.is_unique and set(sub.id) == set(sample.id) and sub.label.isin(C).all()
    sub.to_csv(name, index=False)
    for ref in ['../submissions/submission(2).csv', 'submission_v3_ens_thresh.csv']:
        old = pd.read_csv(ref).label.values; ch = old != sub.label.values
        print(f'{name} vs {ref}: {ch.sum()} rows changed', pd.Series([f"{a}->{b}" for a, b in zip(old[ch], sub.label.values[ch])]).value_counts().head(6).to_dict())
    print(sub.label.value_counts(normalize=True).round(4).to_dict())
