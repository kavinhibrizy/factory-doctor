"""Noise-robust training, leak-free.
For each outer fold: inner 5-fold CV on the TRAINING fold only gives each training row a probability
for its own label. Rows whose own-label probability is low are suspected mislabels and are dropped
(or down-weighted) before training the final fold model. Validation fold and test are never used for this.
Several variants are trained from the same inner OOF so they are compared on identical folds.
"""
import time, json
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from fd_lib import add_expected, DATA

CV_SEED = 2026
PARAMS = dict(objective='multiclass', num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
              feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3, verbose=-1,
              num_threads=12, seed=1)
INNER = dict(PARAMS, learning_rate=0.06)
VARIANTS = {            # name -> (mode, value)
    'base': ('none', None),
    'drop02': ('drop', 0.02),
    'drop05': ('drop', 0.05),
    'drop10': ('drop', 0.10),
    'drop20': ('drop', 0.20),
    'soft': ('weight', None),   # weight = min(1, p_own / 0.3)
}

train = pd.read_csv(f'{DATA}/train_machines.csv')
test = pd.read_csv(f'{DATA}/test_machines.csv')
F_tr = pd.read_parquet('cache/F_train.parquet'); F_te = pd.read_parquet('cache/F_test.parquet')
CLASSES = np.array(sorted(train.label.unique())); y = np.searchsorted(CLASSES, train.label)
healthy = (train.label == 'healthy').values
both = pd.concat([F_tr, F_te], ignore_index=True)

oof = {k: np.zeros((len(train), 5)) for k in VARIANTS}
tp = {k: np.zeros((len(test), 5)) for k in VARIANTS}
p_own_all = np.full(len(train), np.nan)   # last inner estimate per row (diagnostic only)
t0 = time.time()
for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=CV_SEED).split(F_tr, y)):
    fit_mask = np.zeros(len(train), bool); fit_mask[tr] = True
    G = add_expected(both, np.concatenate([fit_mask & healthy, np.zeros(len(F_te), bool)])).astype(np.float32)
    Gtr, Gte = G.iloc[:len(train)].reset_index(drop=True), G.iloc[len(train):].reset_index(drop=True)
    # inner OOF on the training fold only
    inner = np.zeros((len(tr), 5))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=100 + fold).split(tr, y[tr]):
        m = lgb.train(INNER, lgb.Dataset(Gtr.iloc[tr[a]], y[tr[a]]), 350)
        inner[b] = m.predict(Gtr.iloc[tr[b]])
    p_own = inner[np.arange(len(tr)), y[tr]]
    p_own_all[tr] = p_own
    print(f'fold {fold}: inner done {time.time()-t0:.0f}s | suspects p<.05: {(p_own<.05).sum()}', flush=True)
    for name, (mode, v) in VARIANTS.items():
        w = np.ones(len(tr))
        if mode == 'drop':
            w = (p_own >= v).astype(float)
        elif mode == 'weight':
            w = np.minimum(1.0, p_own / 0.3)
        keep = w > 0
        m = lgb.train(PARAMS, lgb.Dataset(Gtr.iloc[tr[keep]], y[tr[keep]], weight=w[keep]), 700)
        oof[name][va] = m.predict(Gtr.iloc[va])
        tp[name] += m.predict(Gte) / 5
        print(f'   {name:7s} dropped={(~keep).sum():4d}  F1={f1_score(y[va], oof[name][va].argmax(1), average="macro"):.4f}  {time.time()-t0:.0f}s', flush=True)

# Evaluation 1: noisy labels (standard). Evaluation 2: excluding rows the BASE model's own
# out-of-fold run considers near-certain mislabels is biased, so instead report per-class errors.
res = {}
for name in VARIANTS:
    pr = oof[name].argmax(1)
    res[name] = dict(f1=round(f1_score(y, pr, average='macro'), 5), errors=int((pr != y).sum()),
                     test_changes_vs_base=int((tp[name].argmax(1) != tp['base'].argmax(1)).sum()))
    np.save(f'cache/oof_nr_{name}.npy', oof[name]); np.save(f'cache/test_nr_{name}.npy', tp[name])
np.save('cache/p_own_inner.npy', p_own_all)
print(json.dumps(res, indent=1))
print(f'total {time.time()-t0:.0f}s')
