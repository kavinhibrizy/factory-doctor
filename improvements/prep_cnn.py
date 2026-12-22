"""Precompute per-machine CNN inputs (each row computed only from its own signal + its own metadata):
  ords : log amplitude spectrum resampled on shaft orders 0..12X (384 pts, 1/32 order, max-pooled)
  envo : log envelope spectrum (450-950 Hz band) on shaft orders 0..16X (256 pts, 1/16 order, max-pooled), median-normalised
  hz   : log amplitude spectrum 1..1024 Hz (1024 pts)
  raw  : signal / its rms (2048 pts)  + log rms kept in meta
  meta : machine type one-hot, mount, load, log power, rpm, age, temp, bearing fault orders, log rms
Uses the refined shaft speed f1 from the v2 feature cache.
"""
import numpy as np, pandas as pd
from scipy import signal
from fd_lib import DATA, bearings

FS, N = 2048, 2048


def sample_orders(A, f, pad, max_order, step, sub=4):
    """Max-pool spectrum A (grid 1/pad Hz) onto order grid [step/2 .. max_order] (bins of width step)."""
    n = len(A)
    fine = (np.arange(int(max_order / step) * sub) + 0.5) * (step / sub)      # fine order grid
    idx = np.rint(np.outer(f, fine) * pad).astype(np.int64)
    idx = np.clip(idx, 0, A.shape[1] - 1)
    v = np.take_along_axis(A, idx, axis=1)
    v = np.where(np.outer(f, fine) < FS / 2 - 2, v, np.nan)
    v = v.reshape(n, -1, sub)
    out = np.nanmax(np.where(np.isnan(v), -np.inf, v), axis=2)
    return np.where(np.isfinite(out), out, np.nan)


def prep(X, df, f, chunk=1000):
    w = np.hanning(N).astype(np.float32)
    sos = signal.butter(4, [450, 950], btype='bandpass', fs=FS, output='sos')
    ords, envo, hz, raw = [], [], [], []
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk].astype(np.float32); x = x - x.mean(1, keepdims=True)
        ff = f[s:s + chunk]
        A16 = np.abs(np.fft.rfft(x * w, n=N * 16, axis=1)) * (2 / w.sum())
        o = np.log(sample_orders(A16, ff, 16, 12, 1 / 32) + 1e-5)
        floor_val = np.nanmin(o, axis=1, keepdims=True)
        ords.append(np.where(np.isnan(o), floor_val, o).astype(np.float32))
        del A16
        e = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x, axis=1), axis=1)); e -= e.mean(1, keepdims=True)
        E = np.abs(np.fft.rfft(e * w, n=N * 8, axis=1))
        E /= np.median(E[:, 3 * 8:400 * 8], axis=1, keepdims=True) + 1e-12
        eo = np.log1p(sample_orders(E, ff, 8, 16, 1 / 16))
        envo.append(np.nan_to_num(eo, nan=0.0).astype(np.float32))
        A1 = np.abs(np.fft.rfft(x * w, axis=1)) * (2 / w.sum())
        hz.append(np.log(A1[:, 1:1025] + 1e-5).astype(np.float32))
        raw.append((x / (x.std(1, keepdims=True) + 1e-9)).astype(np.float16))
    m = df.merge(bearings, on='bearing_model', how='left')
    types = ['pump', 'fan', 'compressor', 'conveyor_motor']
    meta = np.stack([*(m.machine_type == t for t in types), m.sensor_mount == 'motor_base',
                     (m.load_pct - 60) / 23, (np.log(m.power_kw) - 2.6) / 1.1, (m.rpm - 1900) / 850,
                     (m.age_years - 5) / 3, (m.temperature_c - 46) / 7,
                     (m.bpfo_order - 3.8) / 0.8, (m.bpfi_order - 5.9) / 1.0, (m.bsf_order - 2.3) / 0.25,
                     (m.ftf_order - 0.39) / 0.01,
                     (np.log(X.astype(np.float32).std(1)) + 2.5)], 1).astype(np.float32)
    return dict(ords=np.concatenate(ords), envo=np.concatenate(envo), hz=np.concatenate(hz),
                raw=np.concatenate(raw), meta=meta)


if __name__ == '__main__':
    import time
    for split in ['train', 'test']:
        t0 = time.time()
        X = np.load(f'{DATA}/{split}_vibration.npy')
        df = pd.read_csv(f'{DATA}/{split}_machines.csv')
        f = pd.read_parquet(f'cache/F_{split}.parquet')['f1'].values
        d = prep(X, df, f)
        np.savez(f'cache/cnn_{split}.npz', **d)
        print(split, {k: v.shape for k, v in d.items()}, f'{time.time()-t0:.0f}s', flush=True)
