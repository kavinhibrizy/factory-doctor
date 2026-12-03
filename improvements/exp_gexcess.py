"""Generalized 'excess over healthy': for the top-N fault indicators, predict the value a HEALTHY machine would show
(LightGBM regressor on operating conditions + noise floors, trained only on training-fold healthy rows), and add
residual = actual - expected as new features. Healthy training rows get cross-fitted residuals (inner 5-fold) so
they are not artificially small. Then the v2 LGB on [G + gexcess] -> OOF, compared with LGB base 0.97102.
Usage: python exp_gexcess.py <n_targets>"""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
from tune import FOLDS, y, BASE, train
from fd_lib import FLOORS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
imp = pd.read_csv('cache/feature_importance.csv', index_col=0).iloc[:, 0]
COND = ['machine_type', 'motor_base', 'load_pct', 'power_kw', 'age_years', 'temperature_c', 'f1', 'bearing'] + FLOORS
TGT = [c for c in imp.index if not c.startswith('excess') and c not in COND and not c.startswith('b_') or c in
       ('b_n_harm_snr_gt3', 'b_spec_ent_lf', 'b_high_harm_snr_mean', 'b_ord_2_norm', 'b_frac_1x', 'b_spec_ent_hf',
        'b_spec_flat_hf', 'b_env_bearing_max_snr', 'b_env_spec_max_med', 'b_env_bearing_max_norm')]
TGT = [c for c in TGT if not c.startswith('excess')][:N]
RP = dict(objective='l2', learning_rate=0.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8, seed=0)
I_H = int(np.where(np.array(sorted(train.label.unique())) == 'healthy')[0][0])


def gexcess(G, ref_idx):
    """G: all rows (train+test). ref_idx: rows of G used as healthy reference."""
    Z = G[COND].values.astype(np.float32); out = np.zeros((len(G), len(TGT)), np.float32)
    inner = list(KFold(5, shuffle=True, random_state=0).split(ref_idx))
    for j, c in enumerate(TGT):
        v = G[c].values.astype(np.float32); pred_all = np.zeros(len(G)); pred_ref = np.zeros(len(ref_idx))
        for a, b in inner:
            m = lgb.train(RP, lgb.Dataset(Z[ref_idx[a]], v[ref_idx[a]]), 300)
            pred_all += m.predict(Z) / 5; pred_ref[b] = m.predict(Z[ref_idx[b]])
        pred_all[ref_idx] = pred_ref
        out[:, j] = v - pred_all
    return pd.DataFrame(out, columns=[f'gx_{c}' for c in TGT], index=G.index)


print(len(TGT), TGT, flush=True)
oof = np.zeros((len(y), 5)); tp = np.zeros((len(FOLDS[0][1]), 5)); t0 = time.time()
for k, (Gtr, Gte, tr, va) in enumerate(FOLDS):
    G = pd.concat([Gtr, Gte], ignore_index=True)
    ref = tr[y[tr] == I_H]
    G2 = pd.concat([G, gexcess(G, ref)], axis=1)
    A, B = G2.iloc[:len(Gtr)], G2.iloc[len(Gtr):]
    m = lgb.train(BASE, lgb.Dataset(A.iloc[tr], y[tr]), 700)
    oof[va] = m.predict(A.iloc[va]); tp += m.predict(B) / 5
    base_va = np.load('cache/oof_lgb_base.npy')[va]
    print(f'fold {k}: gx F1={f1_score(y[va], oof[va].argmax(1), average="macro"):.4f} base={f1_score(y[va], base_va.argmax(1), average="macro"):.4f} ({time.time()-t0:.0f}s)', flush=True)
np.save(f'cache/oof_x_gx{N}.npy', oof); np.save(f'cache/test_x_gx{N}.npy', tp)
print(f'[gx{N}] OOF F1={f1_score(y, oof.argmax(1), average="macro"):.5f} err={(oof.argmax(1) != y).sum()}  (LGB base 0.97102 / 625)')
