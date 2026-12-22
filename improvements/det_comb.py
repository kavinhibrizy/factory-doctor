"""Narrow-band comb detector for weak bearing knocks. Per-row features only (no cross-row stats)."""
import numpy as np, pandas as pd
from scipy import signal
FS=2048; PAD=8; NF=2048*PAD
BANDS=[(lo,lo+150) for lo in range(300,900,75)]   # 300-450 ... 825-975
SLIPS=np.linspace(0.99,1.01,9)
def comb_features(X, f, orders):
    """orders: n x 4 (bpfo,bpfi,bsf,ftf). Returns DataFrame."""
    n=len(X); X=X-X.mean(1,keepdims=True)
    ff = {'bpfo':orders[:,0]*f,'bpfi':orders[:,1]*f,'bsf':2*orders[:,2]*f}
    best = {k:np.full(n,-np.inf) for k in ff}; best_band={k:np.zeros(n) for k in ff}
    w=np.hanning(2048)
    rows=np.arange(n)[:,None]
    for lo,hi in BANDS:
        sos=signal.butter(4,[lo,hi],btype='bandpass',fs=FS,output='sos')
        e=np.abs(signal.hilbert(signal.sosfiltfilt(sos,X,axis=1),axis=1)); e-=e.mean(1,keepdims=True)
        E=np.abs(np.fft.rfft(e*w,n=NF,axis=1)).astype(np.float32)
        med=np.median(E[:,3*PAD:400*PAD],axis=1)+1e-12
        L=np.log(E/med[:,None]+1e-6)
        for k,fr in ff.items():
            sc=np.full(n,-np.inf)
            for s in SLIPS:
                idx=np.rint(np.outer(fr*s,[1,2,3,4])*PAD).astype(int)
                idx=np.clip(idx,0,NF//2)
                # local max within +-0.25Hz
                v=np.max([L[rows,np.clip(idx+d,0,NF//2)] for d in range(-2,3)],axis=0)
                v=np.where(np.outer(fr*s,[1,2,3,4])<400, v, 0)
                sc=np.maximum(sc, v[:,0]+0.7*v[:,1]+0.5*v[:,2]+0.3*v[:,3])
            upd=sc>best[k]; best_band[k]=np.where(upd,lo,best_band[k]); best[k]=np.maximum(best[k],sc)
    out={f'cmb_{k}':best[k] for k in ff}
    out.update({f'cmb_{k}_band':best_band[k] for k in ff})
    out['cmb_max']=np.max([best[k] for k in ff],axis=0)
    return pd.DataFrame(out).astype(np.float32)
