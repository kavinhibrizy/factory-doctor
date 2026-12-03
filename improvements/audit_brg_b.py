import numpy as np, pandas as pd
from scipy import signal
from fd_lib import DATA, bearings
tr = pd.read_csv(f'{DATA}/train_machines.csv'); F = pd.read_parquet('cache/F_train.parquet')
X = np.load(f'{DATA}/train_vibration.npy').astype(np.float32)
oof = np.load('cache/oof_lgb_base.npy'); C = np.array(sorted(tr.label.unique())); pred = C[oof.argmax(1)]
m = tr.merge(bearings, on='bearing_model', how='left')
f = F.f1.values
lab = tr.label.values
groups = {
 'miss': np.where((lab=='bearing_fault')&(pred=='healthy'))[0],
 'hit_motorbase': np.where((lab=='bearing_fault')&(pred=='bearing_fault')&(tr.sensor_mount=='motor_base'))[0][:400],
 'healthy_motorbase': np.where((lab=='healthy')&(pred=='healthy')&(tr.sensor_mount=='motor_base'))[0][:400],
}
sos = signal.butter(4,[450,950],btype='bandpass',fs=2048,output='sos')
PADN = 2048*8
def env_spec(idx):
    bp = signal.sosfiltfilt(sos, X[idx], axis=1)
    e = np.abs(signal.hilbert(bp, axis=1)); e -= e.mean(1, keepdims=True)
    E = np.abs(np.fft.rfft(e*np.hanning(2048), n=PADN, axis=1))
    E /= np.median(E[:, 3*8:600*8], axis=1, keepdims=True)
    return E
ratios = np.linspace(0.3, 4.2, 391)
for gname, idx in groups.items():
    E = env_spec(idx)
    for fault, col, mult in [('bpfo','bpfo_order',1),('bpfi','bpfi_order',1),('bsf2','bsf_order',2),('shaft',None,1)]:
        ff = f[idx]*(m[col].values[idx]*mult if col else 1)
        fr = np.outer(ff, ratios)*8
        vals = np.take_along_axis(E, np.clip(np.rint(fr).astype(int),0,E.shape[1]-1), axis=1)
        avg = vals.mean(0)
        peaks = {r: avg[np.argmin(np.abs(ratios-r))] for r in (1,2,3)}
        base = np.median(avg)
        print(f'{gname:18s} {fault:5s}  at1x={peaks[1]/base:5.2f} at2x={peaks[2]/base:5.2f} at3x={peaks[3]/base:5.2f}  (n={len(idx)})')
