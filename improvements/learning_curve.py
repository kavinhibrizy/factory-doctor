from tune import *
rng = np.random.default_rng(0)
for frac in [0.5, 0.75, 1.0]:
    oof = np.zeros((len(train), 5))
    for k, (Gtr, Gte, tr, va) in enumerate(FOLDS):
        sub = np.sort(rng.choice(tr, int(len(tr) * frac), replace=False)) if frac < 1 else tr
        m = lgb.train(BASE, lgb.Dataset(Gtr.iloc[sub], y[sub]), 700)
        oof[va] = m.predict(Gtr.iloc[va])
    print(f'train size {frac*0.8*100:.0f}% of data ({int(16000*frac)} rows): F1={f1_score(y, oof.argmax(1), average="macro"):.5f} err={(oof.argmax(1)!=y).sum()}', flush=True)
