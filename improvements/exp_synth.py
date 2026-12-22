"""Physics-based synthetic augmentation (leak-free: built from TRAINING-fold rows only).
imbalance : healthy signal with its 1X component scaled by exp(d), d drawn from the training fold's
            real imbalance 'excess 1X' distribution.
misalign  : healthy signal with 2X (and 3X) scaled by exp(d2), d2 from real misalignment 2X/3X excess.
Usage: python exp_synth.py <mode: imb|mis|both> <weight> [n_per_fold]
"""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import f1_score, confusion_matrix
from fd_lib import all_features, add_expected, DATA
from tune import FOLDS, y, BASE, train

MODE, WEIGHT = sys.argv[1], float(sys.argv[2])
NPF = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
FS = 2048; t = np.arange(2048) / FS
X = np.load(f'{DATA}/train_vibration.npy').astype(np.float32)
F_tr = pd.read_parquet('cache/F_train.parquet'); F_te = pd.read_parquet('cache/F_test.parquet')
f1hz = F_tr.f1.values
CL = np.array(sorted(train.label.unique())); I_IMB, I_MIS, I_H = [int(np.where(CL == c)[0][0]) for c in ('imbalance', 'misalignment', 'healthy')]
w = np.hanning(2048)


def comp(x, f):
    """complex amplitude of the sinusoid at f (per row)."""
    e = np.exp(-2j * np.pi * f[:, None] * t[None, :])
    return (x * w * e).sum(1) * 2 / w.sum()


def scale_order(x, f, order, factor):
    c = comp(x, f * order)
    return x + np.real((c * (factor - 1))[:, None] * np.exp(2j * np.pi * (f * order)[:, None] * t[None, :]))


rng = np.random.default_rng(0)
oof = np.zeros((len(y), 5)); t0 = time.time()
for k, (Gtr, Gte, tr, va) in enumerate(FOLDS):
    ex = Gtr['excess_x1a'].values; ex2 = Gtr['excess_x2a'].values
    h_tr = tr[y[tr] == I_H]
    synth_X, synth_y, synth_df = [], [], []
    if MODE in ('imb', 'both'):
        src = rng.choice(h_tr, NPF, replace=True)
        d = rng.choice(ex[tr][y[tr] == I_IMB], NPF) - rng.choice(ex[h_tr], NPF)     # deconvolve healthy spread roughly
        d = np.clip(d, 0.05, None)
        synth_X.append(scale_order(X[src], f1hz[src], 1, np.exp(d)).astype(np.float32)); synth_y.append(np.full(NPF, I_IMB))
        synth_df.append(train.iloc[src])
    if MODE in ('mis', 'both'):
        src = rng.choice(h_tr, NPF, replace=True)
        d2 = np.clip(rng.choice(ex2[tr][y[tr] == I_MIS], NPF) - rng.choice(ex2[h_tr], NPF), 0.05, None)
        xs = scale_order(X[src], f1hz[src], 2, np.exp(d2))
        xs = scale_order(xs, f1hz[src], 3, np.exp(0.6 * d2))
        synth_X.append(xs.astype(np.float32)); synth_y.append(np.full(NPF, I_MIS)); synth_df.append(train.iloc[src])
    SX = np.concatenate(synth_X); Sy = np.concatenate(synth_y); Sdf = pd.concat(synth_df, ignore_index=True)
    FS_ = all_features(SX, Sdf)
    # excess features for synthetic rows: same healthy reference (training-fold healthy only)
    allF = pd.concat([F_tr, F_te, FS_], ignore_index=True)
    ref = np.zeros(len(allF), bool); ref[h_tr] = True
    G = add_expected(allF, ref).astype(np.float32)
    Gs = G.iloc[len(F_tr) + len(F_te):]
    Xtr = pd.concat([Gtr.iloc[tr], Gs], ignore_index=True)
    ytr = np.concatenate([y[tr], Sy]); wt = np.concatenate([np.ones(len(tr)), np.full(len(Sy), WEIGHT)])
    m = lgb.train(BASE, lgb.Dataset(Xtr, ytr, weight=wt), 700)
    oof[va] = m.predict(Gtr.iloc[va])
    base_va = np.load('cache/oof_lgb_base.npy')[va]
    print(f'fold {k}: synth F1={f1_score(y[va], oof[va].argmax(1), average="macro"):.4f}  base={f1_score(y[va], base_va.argmax(1), average="macro"):.4f}  ({time.time()-t0:.0f}s)', flush=True)
tag = f'synth_{MODE}_w{WEIGHT}'
np.save(f'cache/oof_x_{tag}.npy', oof)
print(f'[{tag}] OOF F1={f1_score(y, oof.argmax(1), average="macro"):.5f} err={(oof.argmax(1) != y).sum()}  (LGB base 0.97102 / 625)')
print(CL); print(confusion_matrix(y, oof.argmax(1)))
