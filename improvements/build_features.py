"""Step 1: compute v2 features once and cache to work/cache/."""
import os, time
import numpy as np, pandas as pd
from fd_lib import all_features, DATA

os.makedirs('cache', exist_ok=True)
for split in ['train', 'test']:
    X = np.load(f'{DATA}/{split}_vibration.npy').astype(np.float32)
    df = pd.read_csv(f'{DATA}/{split}_machines.csv')
    t0 = time.time()
    F = all_features(X, df)
    F.to_parquet(f'cache/F_{split}.parquet')
    print(split, F.shape, f'{time.time()-t0:.0f}s', flush=True)
