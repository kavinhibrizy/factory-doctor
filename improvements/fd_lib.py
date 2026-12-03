"""Factory Doctor v2: feature & model code, taken unchanged from teammate notebook(2).ipynb (cells 5,7,10,12)."""
import os, time
import numpy as np
import pandas as pd
from scipy import signal, stats, fft as sfft
from sklearn.linear_model import Ridge
import lightgbm as lgb
import xgboost as xgb
import torch
from torch import nn
import torch.nn.functional as F

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_JOBS = 8
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'factory_doctor_round1')
bearings = pd.read_csv(os.path.join(DATA, 'bearings.csv'))



# ---- cell 5 ----
FS = 2048


def sample_spectrum(S, freqs_hz, tol_bins=2, bg_inner=5, bg_outer=12):
    """Ambil puncak amplitudo dan local SNR di sekitar target frekuensi per sampel."""
    n, n_bins = S.shape
    rows = np.arange(n)[:, None]
    centers = np.round(freqs_hz).astype(np.int32)

    offsets = np.arange(-tol_bins, tol_bins + 1, dtype=np.int32)[None, :]
    idx = np.clip(centers[:, None] + offsets, 1, n_bins - 1)
    peak = S[rows, idx].max(axis=1)

    bg_off = np.concatenate([
        np.arange(-bg_outer, -bg_inner + 1, dtype=np.int32),
        np.arange(bg_inner, bg_outer + 1, dtype=np.int32),
    ])[None, :]
    bg_idx = np.clip(centers[:, None] + bg_off, 1, n_bins - 1)
    bg_med = np.median(S[rows, bg_idx], axis=1)
    snr = peak / (bg_med + 1e-6)
    return peak, snr


def extract_features(X, df, bearings_df):
    n = len(df)
    cols_meta = ['machine_type', 'rpm', 'load_pct', 'power_kw', 'bearing_model', 'sensor_mount', 'age_years', 'temperature_c']
    m = df[cols_meta].merge(bearings_df, on='bearing_model', how='left')
    f1 = m['rpm'].values.astype(np.float32) / 60.0

    # 1. Time-domain & waveform asymmetry
    rms = X.std(axis=1)
    abs_x = np.abs(X)
    mean_abs = abs_x.mean(axis=1)
    peak = abs_x.max(axis=1)
    pos_max = X.max(axis=1)
    neg_max = (-X).max(axis=1)
    p01, p05, p95, p99 = np.percentile(X, [1, 5, 95, 99], axis=1)
    zcr = np.mean(np.diff(np.signbit(X), axis=1), axis=1).astype(np.float32)

    feats = {
        'rms': rms,
        'log_rms': np.log(rms + 1e-6),
        'peak': peak,
        'crest': peak / (rms + 1e-6),
        'kurtosis': stats.kurtosis(X, axis=1),
        'skew': stats.skew(X, axis=1),
        'shape_factor': rms / (mean_abs + 1e-6),
        'impulse_factor': peak / (mean_abs + 1e-6),
        'asym_ratio': np.maximum(pos_max, neg_max) / (np.minimum(pos_max, neg_max) + 1e-6),
        'asym_diff_norm': (pos_max - neg_max) / (rms + 1e-6),
        'p01': p01,
        'p99': p99,
        'tail_ratio': (p99 - p01) / (p95 - p05 + 1e-6),
        'zcr': zcr,
    }

    # 2. Hann-windowed FFT spectrum
    win = np.hanning(FS).astype(np.float32)
    win /= win.mean()
    A = (np.abs(np.fft.rfft(X * win, axis=1)) / (FS / 2)).astype(np.float32)
    P = A ** 2
    total_pow = P[:, 1:].sum(axis=1) + 1e-12

    bands = [1, 15, 35, 65, 110, 200, 350, 500, 700, 900, 1025]
    for a, b in zip(bands[:-1], bands[1:]):
        e = P[:, a:b].sum(axis=1)
        feats[f'band_log_{a}_{b}'] = np.log(e + 1e-10)
        feats[f'band_frac_{a}_{b}'] = e / total_pow

    feats['hf_lf_ratio'] = np.log((P[:, 450:950].sum(axis=1) + 1e-10) / (P[:, 5:300].sum(axis=1) + 1e-10))

    for name, a, b in [('lf', 10, 400), ('hf', 400, 950)]:
        sub_p = P[:, a:b] + 1e-12
        sub_p_norm = sub_p / sub_p.sum(axis=1, keepdims=True)
        feats[f'spec_ent_{name}'] = -np.sum(sub_p_norm * np.log(sub_p_norm), axis=1)
        feats[f'spec_flat_{name}'] = np.exp(np.mean(np.log(sub_p), axis=1)) / np.mean(sub_p, axis=1)

    # Electrical hum 50 Hz & 100 Hz
    for hum in (50.0, 100.0):
        hp, hsnr = sample_spectrum(A, np.full(n, hum, dtype=np.float32), tol_bins=1)
        feats[f'hum_{int(hum)}_log'] = np.log(hp + 1e-6)
        feats[f'hum_{int(hum)}_norm'] = hp / (rms + 1e-6)
        feats[f'hum_{int(hum)}_snr'] = np.log1p(hsnr)

    A_clean = A.copy()
    A_clean[:, 49:52] = np.median(A[:, 45:56], axis=1, keepdims=True)
    A_clean[:, 99:102] = np.median(A[:, 95:106], axis=1, keepdims=True)

    # 3. Order-tracked harmonics & half-orders
    int_orders = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    half_orders = [0.5, 1.5, 2.5, 3.5, 4.5]
    ord_peaks, ord_snrs = {}, {}

    for o in int_orders + half_orders:
        tol = 2 if o <= 3 else 3
        pk, snr = sample_spectrum(A, o * f1, tol_bins=tol)
        key = str(o).replace('.', '_')
        ord_peaks[o] = pk
        ord_snrs[o] = snr
        feats[f'ord_{key}_norm'] = pk / (rms + 1e-6)
        feats[f'ord_{key}_log'] = np.log(pk + 1e-6)
        feats[f'ord_{key}_snr'] = np.log1p(snr)

    for o in (1, 2, 3):
        pk_c, snr_c = sample_spectrum(A_clean, o * f1, tol_bins=2)
        feats[f'ord_{o}_clean_log'] = np.log(pk_c + 1e-6)
        feats[f'ord_{o}_clean_snr'] = np.log1p(snr_c)

    feats['ratio_2x_1x'] = np.log((ord_peaks[2] + 1e-6) / (ord_peaks[1] + 1e-6))
    feats['ratio_3x_1x'] = np.log((ord_peaks[3] + 1e-6) / (ord_peaks[1] + 1e-6))
    feats['ratio_3x_2x'] = np.log((ord_peaks[3] + 1e-6) / (ord_peaks[2] + 1e-6))
    feats['ratio_4x_2x'] = np.log((ord_peaks[4] + 1e-6) / (ord_peaks[2] + 1e-6))

    high_harm_sum = sum(ord_peaks[o] for o in range(4, 11))
    half_sum = sum(ord_peaks[o] for o in half_orders)
    feats['high_harm_sum_norm'] = high_harm_sum / (rms + 1e-6)
    feats['high_harm_vs_1x'] = np.log((high_harm_sum + 1e-6) / (ord_peaks[1] + 1e-6))
    feats['half_sum_norm'] = half_sum / (rms + 1e-6)
    feats['half_vs_1x'] = np.log((half_sum + 1e-6) / (ord_peaks[1] + 1e-6))
    feats['high_harm_snr_mean'] = np.mean([np.log1p(ord_snrs[o]) for o in range(4, 11)], axis=0)
    feats['half_snr_mean'] = np.mean([np.log1p(ord_snrs[o]) for o in half_orders], axis=0)
    feats['half_snr_max'] = np.max([np.log1p(ord_snrs[o]) for o in half_orders], axis=0)
    feats['n_harm_snr_gt3'] = sum((ord_snrs[o] > 3.0).astype(np.float32) for o in range(2, 11))
    feats['n_half_snr_gt25'] = sum((ord_snrs[o] > 2.5).astype(np.float32) for o in half_orders)
    feats['frac_1x'] = (ord_peaks[1] ** 2) / total_pow
    feats['frac_2x3x'] = (ord_peaks[2] ** 2 + ord_peaks[3] ** 2) / total_pow
    feats['non_1x_log_rms'] = np.log(np.sqrt(np.maximum(total_pow - ord_peaks[1] ** 2, 1e-12)))

    feats['dist_2x_50'] = np.abs(2.0 * f1 - 50.0)
    feats['dist_2x_100'] = np.abs(2.0 * f1 - 100.0)
    feats['dist_1x_50'] = np.abs(f1 - 50.0)

    # 4. Band-pass (400-980 Hz) + Hilbert Envelope Spectrum
    sos = signal.butter(4, [400, 980], btype='bandpass', fs=FS, output='sos')
    X_bp = signal.sosfiltfilt(sos, X, axis=1).astype(np.float32)
    bp_rms = X_bp.std(axis=1)
    feats['bp_rms'] = bp_rms
    feats['bp_log_rms'] = np.log(bp_rms + 1e-6)
    feats['bp_rms_ratio'] = bp_rms / (rms + 1e-6)
    feats['bp_kurtosis'] = stats.kurtosis(X_bp, axis=1)
    feats['bp_crest'] = np.abs(X_bp).max(axis=1) / (bp_rms + 1e-6)

    env = np.abs(signal.hilbert(X_bp, axis=1)).astype(np.float32)
    env -= env.mean(axis=1, keepdims=True)
    env_rms = env.std(axis=1)
    E = (np.abs(np.fft.rfft(env * win, axis=1)) / (FS / 2)).astype(np.float32)

    bpfo = m['bpfo_order'].values.astype(np.float32) * f1
    bpfi = m['bpfi_order'].values.astype(np.float32) * f1
    bsf2 = 2.0 * m['bsf_order'].values.astype(np.float32) * f1
    ftf = m['ftf_order'].values.astype(np.float32) * f1

    bearing_targets = {
        'bpfo_1': (bpfo, 2), 'bpfo_2': (2.0 * bpfo, 3), 'bpfo_3': (3.0 * bpfo, 4),
        'bpfi_1': (bpfi, 2), 'bpfi_2': (2.0 * bpfi, 4),
        'bpfi_sb_m': (bpfi - f1, 2), 'bpfi_sb_p': (bpfi + f1, 2),
        'bsf2_1': (bsf2, 2), 'bsf2_2': (2.0 * bsf2, 3),
        'bsf2_sb_m': (bsf2 - ftf, 2), 'bsf2_sb_p': (bsf2 + ftf, 2),
        'ftf': (ftf, 2), 'env_1x': (f1, 2), 'env_2x': (2.0 * f1, 2), 'env_3x': (3.0 * f1, 2),
    }
    b_snrs, b_norms = [], []
    for name, (freq_arr, tol) in bearing_targets.items():
        pk, snr = sample_spectrum(E, freq_arr, tol_bins=tol)
        feats[f'env_{name}_norm'] = pk / (env_rms + 1e-6)
        feats[f'env_{name}_snr'] = np.log1p(snr)
        if name in ('bpfo_1', 'bpfo_2', 'bpfo_3', 'bpfi_1', 'bpfi_2', 'bsf2_1', 'bsf2_2'):
            b_snrs.append(snr)
            b_norms.append(pk / (env_rms + 1e-6))

    feats['env_bearing_max_snr'] = np.log1p(np.max(b_snrs, axis=0))
    feats['env_bearing_sum_snr'] = np.sum([np.log1p(s) for s in b_snrs], axis=0)
    feats['env_bearing_max_norm'] = np.max(b_norms, axis=0)
    feats['env_spec_max_med'] = E[:, 3:600].max(axis=1) / (np.median(E[:, 3:600], axis=1) + 1e-6)

    # 5. Machine metadata
    feats['rpm'] = m['rpm'].values.astype(np.float32)
    feats['f1'] = f1
    feats['load_pct'] = m['load_pct'].values.astype(np.float32)
    feats['power_kw'] = m['power_kw'].values.astype(np.float32)
    feats['age_years'] = m['age_years'].values.astype(np.float32)
    feats['temperature_c'] = m['temperature_c'].values.astype(np.float32)
    feats['motor_base'] = (m['sensor_mount'].values == 'motor_base').astype(np.float32)
    for ty in ['pump', 'fan', 'compressor', 'conveyor_motor']:
        feats[f'mt_{ty}'] = (m['machine_type'].values == ty).astype(np.float32)
    feats['bpfo_order'] = m['bpfo_order'].values.astype(np.float32)
    feats['bpfi_order'] = m['bpfi_order'].values.astype(np.float32)
    feats['bsf_order'] = m['bsf_order'].values.astype(np.float32)
    feats['ftf_order'] = m['ftf_order'].values.astype(np.float32)

    return pd.DataFrame(feats)

# ---- cell 7 ----
FS = 2048
N = 2048
PAD = 16                      # zero padding: 1/16 Hz grid
NFFT = N * PAD
ORDERS = [0.5 * i for i in range(1, 25)]      # 0.5X ... 12X
ENV_BANDS = [(450, 950), (350, 1000), (650, 1000), (250, 600)]


def windowed_spectrum(X, nfft=NFFT):
    w = np.hanning(X.shape[1]).astype(np.float32)
    return (np.abs(sfft.rfft(X * w, n=nfft, axis=1, workers=-1)) * (2.0 / w.sum())).astype(np.float32)


def at(A, freqs, half_width=0.5, pad=PAD):
    """Max amplitude within +-half_width Hz of freqs (shape n or n x m)."""
    f = np.asarray(freqs)
    one = f.ndim == 1
    if one:
        f = f[:, None]
    off = np.arange(-int(half_width * pad), int(half_width * pad) + 1)
    idx = np.clip(np.rint(f[:, :, None] * pad).astype(np.int64) + off, 0, A.shape[1] - 1)
    out = A[np.arange(len(A))[:, None, None], idx].max(axis=2)
    out = np.where(f < (N / 2 - 1), out, 0.0)
    return out[:, 0] if one else out


def floor_at(A, freqs, pad=PAD):
    """Local noise floor: median amplitude 3..14 Hz away from freqs."""
    f = np.asarray(freqs)
    off = np.concatenate([np.arange(-14, -2.9, 0.5), np.arange(3, 14.1, 0.5)])
    idx = np.clip(np.rint((f[:, :, None] + off) * pad).astype(np.int64), pad, A.shape[1] - 1)
    return np.median(A[np.arange(len(A))[:, None, None], idx], axis=2)


def refine_shaft_hz(A, f1):
    """The tachometer is only +-0.5% accurate: pick the speed whose harmonic comb fits best."""
    ratios = np.linspace(0.993, 1.007, 57)
    k = np.arange(1, 7)
    floor = np.median(A[:, PAD:], axis=1)
    score = np.empty((len(A), len(ratios)), np.float32)
    for j, r in enumerate(ratios):
        amp = at(A, np.outer(f1 * r, k), half_width=0.07)
        score[:, j] = np.log1p(amp / (3 * floor[:, None])).sum(axis=1)
    score -= 0.02 * np.abs(ratios - 1) / 0.005      # mild preference for the tachometer
    return f1 * ratios[score.argmax(axis=1)]


def harmonic_decompose(x, f):
    """Least-squares fit of shaft harmonics (and mains hum) to one signal."""
    t = np.arange(N) / FS
    freqs = [o * f for o in ORDERS if o * f < 1000]
    n_shaft = len(freqs)
    for hum in (50.0, 100.0):
        if min(abs(hum - q) for q in freqs) > 0.8:
            freqs.append(hum)
    ph = 2 * np.pi * np.outer(t, freqs)
    M = np.concatenate([np.cos(ph), np.sin(ph), np.ones((N, 1))], axis=1)
    coef = np.linalg.solve(M.T @ M + 1e-6 * np.eye(M.shape[1]), M.T @ x)
    m = len(freqs)
    c = coef[:m] - 1j * coef[m:2 * m]
    shaft = M[:, :n_shaft] @ coef[:n_shaft] + M[:, m:m + n_shaft] @ coef[m:m + n_shaft]
    resid = x - M @ coef
    return c[:n_shaft], shaft, resid


def decomposition_features(X, f):
    n = len(X)
    amp = np.zeros((n, len(ORDERS)), np.float32)
    phase = np.zeros((n, 6), np.float32)
    shaft = np.zeros_like(X)
    resid = np.zeros_like(X)
    for i in range(n):
        c, s, r = harmonic_decompose(X[i].astype(np.float64), f[i])
        amp[i, :len(c)] = np.abs(c)
        shaft[i], resid[i] = s, r
        i1 = ORDERS.index(1)
        for j, o in enumerate((2, 3, 4)):
            if ORDERS.index(o) < len(c):
                d = np.angle(c[ORDERS.index(o)]) - o * np.angle(c[i1])
                phase[i, 2 * j], phase[i, 2 * j + 1] = np.cos(d), np.sin(d)
    return amp, phase, shaft, resid


def envelope_features(src, f, orders, tag, bands):
    """Envelope spectrum at each bearing fault frequency, searching +-2.5% for slip."""
    n = len(f)
    bpfo, bpfi, bsf, ftf = (orders[:, i] * f for i in range(4))
    faults = {'bpfo': (bpfo, None), 'bpfi': (bpfi, f), 'bsf': (2 * bsf, ftf)}
    slips = np.linspace(0.975, 1.025, 41)
    out = {}
    best_per_fault = {k: np.zeros(n) for k in faults}
    for lo, hi in bands:
        sos = signal.butter(4, [lo, min(hi, 1020)], btype='bandpass', fs=FS, output='sos')
        bp = signal.sosfiltfilt(sos, src, axis=1).astype(np.float32)
        env = np.abs(signal.hilbert(bp, axis=1)).astype(np.float32)
        key = f'{tag}{lo}'
        bp_rms = bp.std(axis=1) + 1e-9
        out[f'{key}_log_rms'] = np.log(bp_rms)
        out[f'{key}_kurt'] = stats.kurtosis(bp, axis=1)
        out[f'{key}_crest'] = np.abs(bp).max(axis=1) / bp_rms
        out[f'{key}_env_cv'] = env.std(axis=1) / (env.mean(axis=1) + 1e-9)
        sq = env ** 2
        sq -= sq.mean(axis=1, keepdims=True)
        for kind, e in (('env', env - env.mean(axis=1, keepdims=True)), ('sq', sq)):
            E = windowed_spectrum(e)
            med = np.median(E[:, 3 * PAD:700 * PAD], axis=1) + 1e-12
            total = np.sqrt((e ** 2).mean(axis=1)) + 1e-12
            for name, (ff, mod) in faults.items():
                score = np.empty((n, len(slips)), np.float32)
                for j, s in enumerate(slips):
                    amp = at(E, np.outer(ff * s, [1, 2, 3]), half_width=0.4)
                    score[:, j] = np.log1p(amp / med[:, None]).sum(axis=1)
                j = score.argmax(axis=1)
                s = slips[j]
                a = at(E, np.outer(ff * s, [1, 2, 3, 4]), half_width=0.4)
                pre = f'{key}_{kind}_{name}'
                out[f'{pre}_score'] = score.max(axis=1)
                out[f'{pre}_slip'] = s
                for h in range(3):
                    out[f'{pre}_h{h + 1}'] = a[:, h] / med
                out[f'{pre}_depth'] = a[:, 0] / total
                if mod is not None:
                    sb = at(E, np.stack([ff * s - mod, ff * s + mod, 2 * ff * s - mod, 2 * ff * s + mod], 1), 0.6)
                    out[f'{pre}_sb'] = sb.mean(axis=1) / med
                    out[f'{pre}_mod'] = at(E, mod, 0.6) / med
                best_per_fault[name] = np.maximum(best_per_fault[name], score.max(axis=1))
            for o in (1, 2, 3):
                out[f'{key}_{kind}_shaft{o}'] = at(E, o * f, 0.5) / med
            # strongest envelope peak anywhere, and how far it is from any fault frequency
            lo_i, hi_i = 15 * PAD, 600 * PAD
            pk = E[:, lo_i:hi_i].argmax(axis=1) + lo_i
            fpk = pk / PAD
            out[f'{key}_{kind}_peak_snr'] = E[np.arange(n), pk] / med
            out[f'{key}_{kind}_peak_order'] = fpk / f
            dist = [np.abs(fpk / (h * ff) - 1) for ff, _ in faults.values() for h in (1, 2, 3)]
            out[f'{key}_{kind}_peak_fault_dist'] = np.min(dist, axis=0)
        # autocorrelation of the envelope at the fault period
        e = env - env.mean(axis=1, keepdims=True)
        spec = sfft.rfft(e, n=2 * N, axis=1, workers=-1)
        ac = sfft.irfft(np.abs(spec) ** 2, axis=1, workers=-1)[:, :N // 2]
        ac /= ac[:, :1] + 1e-12
        for name, (ff, _) in faults.items():
            best = np.full(n, -1.0)
            for s in np.linspace(0.98, 1.02, 21):
                lag = FS / (ff * s)
                vals = []
                for h in (1, 2):
                    pos = np.clip(h * lag, 1, N // 2 - 2)
                    i0 = pos.astype(int)
                    w = pos - i0
                    vals.append(ac[np.arange(n), i0] * (1 - w) + ac[np.arange(n), i0 + 1] * w)
                best = np.maximum(best, np.mean(vals, axis=0))
            out[f'{key}_ac_{name}'] = best
    for k, v in best_per_fault.items():
        out[f'{tag}_best_{k}'] = v
    out[f'{tag}_best_any'] = np.max(list(best_per_fault.values()), axis=0)
    return out


def burst_features(resid, f, orders):
    """Find individual knocks and test whether their spacing matches a fault period."""
    sos = signal.butter(4, [450, 950], btype='bandpass', fs=FS, output='sos')
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, resid, axis=1), axis=1))
    n = len(f)
    names = ['count', 'mean_h', 'max_h', 'match_bpfo', 'match_bpfi', 'match_bsf', 'gap_cv']
    out = np.zeros((n, len(names)), np.float32)
    for i in range(n):
        e = env[i]
        med = np.median(e) + 1e-12
        ff = np.array([orders[i, 0], orders[i, 1], 2 * orders[i, 2]]) * f[i]
        pk, prop = signal.find_peaks(e, height=3.0 * med, distance=max(int(0.6 * FS / ff.max()), 4))
        if len(pk) == 0:
            continue
        h = prop['peak_heights'] / med
        out[i, :3] = len(pk), h.mean(), h.max()
        if len(pk) > 1:
            d = (pk[:, None] - pk[None, :])[np.triu_indices(len(pk), 1)[::-1]] / FS
            d = np.abs(d)
            for j in range(3):
                cyc = d * ff[j]
                near = (np.abs(cyc - np.rint(cyc)) < 0.08) & (np.rint(cyc) >= 1) & (cyc < 4.5)
                out[i, 3 + j] = near.sum() / len(pk)
            gaps = np.diff(pk)
            out[i, 6] = gaps.std() / gaps.mean()
    return {f'burst_{nm}': out[:, j] for j, nm in enumerate(names)}


def extract(X, df, bearings):
    X = X.astype(np.float32)
    X = X - X.mean(axis=1, keepdims=True)
    m = df.merge(bearings, on='bearing_model', how='left')
    orders = m[['bpfo_order', 'bpfi_order', 'bsf_order', 'ftf_order']].values
    tach = m['rpm'].values / 60.0
    A = windowed_spectrum(X)
    f = refine_shaft_hz(A, tach)
    ft = {}

    # time domain
    rms = X.std(axis=1)
    ft['log_rms'] = np.log(rms)
    ft['crest'] = np.abs(X).max(axis=1) / rms
    ft['kurt'] = stats.kurtosis(X, axis=1)
    ft['skew'] = stats.skew(X, axis=1)
    q = np.percentile(X, [1, 10, 50, 90, 99], axis=1)
    for name, v in zip(['p01', 'p10', 'p50', 'p90', 'p99'], q):
        ft[name] = v / rms
    ft['zcr'] = np.mean(np.diff(np.signbit(X), axis=1), axis=1)

    # spectrum at the shaft orders
    freqs = np.outer(f, ORDERS)
    amp = at(A, freqs, half_width=0.4)
    flo = floor_at(A, freqs) + 1e-12
    for j, o in enumerate(ORDERS):
        ft[f'o{o}_log'] = np.log(amp[:, j] + 1e-6)
        ft[f'o{o}_snr'] = np.log1p(amp[:, j] / flo[:, j])
        ft[f'o{o}_rel'] = amp[:, j] / rms

    # least-squares harmonic amplitudes, phases, shaft waveform and residual
    c_amp, phase, shaft, resid = decomposition_features(X, f)
    c = {o: c_amp[:, j] for j, o in enumerate(ORDERS)}
    for o in ORDERS:
        ft[f'ls{o}_log'] = np.log(c[o] + 1e-5)
    for j in range(phase.shape[1]):
        ft[f'phase{j}'] = phase[:, j]
    eps = 1e-5
    ints, halves = [o for o in ORDERS if o == int(o)], [o for o in ORDERS if o != int(o)]
    for a, b in [(2, 1), (3, 1), (3, 2), (4, 2), (0.5, 1)]:
        ft[f'r{a}_{b}'] = np.log((c[a] + eps) / (c[b] + eps))
    for name, group in [('h2_4', [2, 3, 4]), ('h4_12', [o for o in ints if o >= 4]), ('half', halves)]:
        s = np.sqrt(sum(c[o] ** 2 for o in group))
        ft[f'{name}_log'] = np.log(s + eps)
        ft[f'{name}_vs1'] = np.log((s + eps) / (c[1] + eps))
    ft['n_int_snr4'] = sum((amp[:, ORDERS.index(o)] > 4 * flo[:, ORDERS.index(o)]).astype(float) for o in ints[1:])
    ft['n_half_snr4'] = sum((amp[:, ORDERS.index(o)] > 4 * flo[:, ORDERS.index(o)]).astype(float) for o in halves)
    for name, s in [('shaft', shaft), ('resid', resid)]:
        sd = s.std(axis=1) + 1e-9
        ft[f'{name}_log_rms'] = np.log(sd)
        ft[f'{name}_frac'] = sd / rms
        ft[f'{name}_skew'] = stats.skew(s, axis=1)
        ft[f'{name}_kurt'] = stats.kurtosis(s, axis=1)
        ft[f'{name}_asym'] = np.log((s.max(axis=1) + 1e-9) / (-s.min(axis=1) + 1e-9))
        ft[f'{name}_crest'] = np.abs(s).max(axis=1) / sd

    # mains hum and the largest tones that are not shaft harmonics or hum
    for hum in (50.0, 100.0):
        ft[f'hum{int(hum)}_log'] = np.log(at(A, np.full(len(f), hum), 0.3) + 1e-6)
    for k, o in [(50.0, 1), (50.0, 2), (100.0, 2), (100.0, 1)]:
        ft[f'dist_{o}x_{int(k)}'] = np.minimum(np.abs(o * f - k), 10)
    R = windowed_spectrum(resid, nfft=N).copy()
    lf = R[:, 5:400].copy()
    for t in range(3):
        j = lf.argmax(axis=1)
        v = lf[np.arange(len(f)), j]
        ft[f'tone{t}_rel'] = v / rms
        ft[f'tone{t}_order'] = (j + 5) / f
        for d in range(-3, 4):
            lf[np.arange(len(f)), np.clip(j + d, 0, lf.shape[1] - 1)] = 0
    P = R ** 2
    for a, b in zip([1, 60, 200, 400, 500, 700, 900], [60, 200, 400, 500, 700, 900, 1025]):
        ft[f'rband_{a}'] = np.log(P[:, a:b].sum(axis=1) + 1e-10)

    # bearing knocks
    ft.update(envelope_features(resid, f, orders, 'e', ENV_BANDS))
    ft.update(burst_features(resid, f, orders))

    # machine details
    ft['f1'] = f
    ft['tach_dev'] = f / tach - 1
    for col in ['load_pct', 'power_kw', 'age_years', 'temperature_c']:
        ft[col] = m[col].values
    ft['machine_type'] = m['machine_type'].map({'pump': 0, 'fan': 1, 'compressor': 2, 'conveyor_motor': 3}).values
    ft['motor_base'] = (m['sensor_mount'] == 'motor_base').astype(int).values
    ft['bearing'] = m['bearing_model'].astype(str).map({b: i for i, b in enumerate(bearings.bearing_model.astype(str))}).values
    # 1X relative to what this kind of machine and mount would show at this load
    ft['o1_load_adj'] = ft['ls1.0_log'] - 0.006 * m['load_pct'].values
    out = pd.DataFrame(ft).astype(np.float32)
    return out.replace([np.inf, -np.inf], np.nan)


def extract_chunked(X, df, bearings, chunk=2000):
    parts = [extract(X[i:i + chunk], df.iloc[i:i + chunk], bearings) for i in range(0, len(df), chunk)]
    return pd.concat(parts, ignore_index=True)


def floor_features(X):
    """Median spectral level in several bands: a knock/tone-proof estimate of each machine's own gain."""
    A = windowed_spectrum(X.astype(np.float32) - X.mean(axis=1, keepdims=True).astype(np.float32), nfft=N)
    L = np.log(A + 1e-6)
    out = {}
    for a, b in [(3, 1024), (5, 150), (150, 400), (400, 700), (700, 1024), (200, 450)]:
        out[f'floor_{a}_{b}'] = np.median(L[:, a:b], axis=1)
    return pd.DataFrame(out).astype(np.float32)


def add_gain_relative(F, floors):
    """Express vibration levels relative to the machine's own noise floor."""
    F = pd.concat([F.reset_index(drop=True), floors], axis=1)
    new = {}
    levels = {'o1': F['ls1.0_log'], 'o2': F['ls2.0_log'], 'o3': F['ls3.0_log'], 'rms': F['log_rms'],
              'shaft': F['shaft_log_rms'], 'resid': F['resid_log_rms'], 'hi': F['h4_12_log'], 'half': F['half_log'],
              'tone0': np.log(F['tone0_rel'] + 1e-6) + F['log_rms'], 'hum50': F['hum50_log']}
    for name, v in levels.items():
        for fl in ['floor_3_1024', 'floor_5_150', 'floor_700_1024']:
            new[f'{name}_vs_{fl}'] = v - F[fl]
    return pd.concat([F, pd.DataFrame(new).astype(np.float32)], axis=1)

# ---- cell 10 ----
FLOORS = ['floor_3_1024', 'floor_5_150', 'floor_150_400', 'floor_400_700', 'floor_700_1024', 'floor_200_450']
TARGETS = {'x1': 'ls1.0_log', 'x2': 'ls2.0_log', 'x3': 'ls3.0_log'}


def design(F, extra):
    group = (F['machine_type'] * 2 + F['motor_base']).astype(int).values
    G = np.eye(8, dtype=np.float32)[group]
    load = (F['load_pct'].values / 100)[:, None]
    lf = np.log(F['f1'].values)[:, None]
    cont = F[FLOORS + extra].values
    return np.concatenate([G, G * load, G * lf, cont, F[['age_years', 'temperature_c']].values / 10], axis=1)


def add_expected(F, healthy_fit_mask):
    """How far 1X/2X/3X sit above what a HEALTHY machine with the same gain would show.

    The reference model only ever sees rows selected by healthy_fit_mask (training-fold healthy rows)."""
    out = {}
    for name, col in TARGETS.items():
        others = [c for k, c in TARGETS.items() if k != name]
        for tag, extra in (('a', others), ('b', [])):
            Z = design(F, extra)
            m = Ridge(alpha=1.0).fit(Z[healthy_fit_mask], F[col].values[healthy_fit_mask])
            out[f'excess_{name}{tag}'] = (F[col].values - m.predict(Z)).astype(np.float32)
        # 1X-only reference, so one raised harmonic cannot hide another
    for name, only in (('x1_from2', 'ls2.0_log'), ('x2_from1', 'ls1.0_log')):
        col = TARGETS[name[:2]]
        Z = design(F, [only])
        m = Ridge(alpha=1.0).fit(Z[healthy_fit_mask], F[col].values[healthy_fit_mask])
        out[f'excess_{name}'] = (F[col].values - m.predict(Z)).astype(np.float32)
    return pd.concat([F, pd.DataFrame(out, index=F.index)], axis=1)

# ---- cell 12 ----
def meta_matrix(df):
    types = ['pump', 'fan', 'compressor', 'conveyor_motor']
    cols = [(df.machine_type == t).astype(float).values for t in types]
    cols += [(df.sensor_mount == 'motor_base').astype(float).values, (df.load_pct.values - 60) / 23,
             (np.log(df.power_kw.values) - 2.6) / 1.1, (df.rpm.values - 1900) / 850,
             (df.temperature_c.values - 46) / 7]
    return np.stack(cols, 1).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, n_features, n_meta=9):
        super().__init__()
        self.body = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_features, 192), nn.BatchNorm1d(192), nn.SiLU(),
                                  nn.Dropout(0.3), nn.Linear(192, 96), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(96 + n_meta, 192), nn.BatchNorm1d(192), nn.SiLU(),
                                  nn.Dropout(0.3), nn.Linear(192, 5))

    def forward(self, x, meta):
        return self.head(torch.cat([meta, self.body(x)], 1))


def train_mlp(X_tr, M_tr, y_tr, eval_sets, seed, epochs=25, bs=128, lr=3e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    med = np.nanmedian(X_tr, 0)                      # scaling statistics: training rows only
    q1, q3 = np.nanpercentile(X_tr, [25, 75], axis=0)
    iqr = np.where(q3 - q1 > 1e-6, q3 - q1, 1.0)
    prep = lambda A: torch.from_numpy(np.clip((np.where(np.isnan(A), med, A) - med) / iqr, -8, 8).astype(np.float32))
    x, meta, target_all = prep(X_tr).to(DEVICE), torch.from_numpy(M_tr).to(DEVICE), torch.from_numpy(y_tr).to(DEVICE)
    model = MLP(x.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = len(y_tr) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps * epochs, pct_start=0.2)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(y_tr))
        for s in range(steps):
            idx = torch.from_numpy(order[s * bs:(s + 1) * bs]).to(DEVICE)
            xb, mb = x[idx], meta[idx]
            target = F.one_hot(target_all[idx], 5).float()
            if rng.random() < 0.5:                                   # mixup
                lam = float(rng.beta(0.2, 0.2))
                lam = max(lam, 1 - lam)
                perm = torch.randperm(len(idx)).to(DEVICE)
                xb = lam * xb + (1 - lam) * xb[perm]
                mb = lam * mb + (1 - lam) * mb[perm]
                target = lam * target + (1 - lam) * target[perm]
            target = target * 0.97 + 0.03 / 5                        # ~1% of train labels are wrong
            loss = -(target * F.log_softmax(model(xb, mb), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    with torch.no_grad():
        return [F.softmax(model(prep(A).to(DEVICE), torch.from_numpy(M).to(DEVICE)), 1).cpu().numpy()
                for A, M in eval_sets]


def fit_fold(Xtr, ytr, Mtr, evals):
    # Train the 3 models on one training fold; return {name: [probabilities per eval set]}
    out = {}
    params = dict(objective='multiclass', num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=30,
                  feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=3, verbose=-1,
                  num_threads=N_JOBS, seed=1)
    m = lgb.train(params, lgb.Dataset(Xtr, ytr), 700)
    out['lgb'] = [m.predict(A) for A, _ in evals]
    m = xgb.XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.4,
                          reg_lambda=3, min_child_weight=3, tree_method='hist', n_jobs=N_JOBS, random_state=2)
    m.fit(Xtr, ytr)
    out['xgb'] = [m.predict_proba(A) for A, _ in evals]
    sets = [(A.values, M) for A, M in evals]
    runs = [train_mlp(Xtr.values, Mtr, ytr, sets, seed=s) for s in range(3)]
    out['mlp'] = [np.mean([r[k] for r in runs], axis=0) for k in range(len(evals))]
    return out

def all_features(X, df):
    new = extract_chunked(X, df, bearings)
    new = add_gain_relative(new, floor_features(X))
    old = extract_features(X, df, bearings).add_prefix('b_').reset_index(drop=True)
    return pd.concat([new, old], axis=1).astype(np.float32)
