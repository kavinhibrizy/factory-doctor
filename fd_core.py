"""Pure NumPy/SciPy/sklearn feature extraction, inference, and signal simulation for Factory Doctor.

Mirrors improvements/fd_lib.py exactly (without importing PyTorch) so the Streamlit HMI
stays lean, fast, and mathematically identical to the 642-feature competition pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import fft as sfft
from scipy import signal, stats
from sklearn.linear_model import Ridge

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "experiments" / "cache"

FS = 2048
N = 2048
PAD = 16
NFFT = N * PAD
ORDERS = [0.5 * i for i in range(1, 25)]  # 0.5X ... 12X
ENV_BANDS = [(450, 950), (350, 1000), (650, 1000), (250, 600)]
FLOORS = [
    "floor_3_1024",
    "floor_5_150",
    "floor_150_400",
    "floor_400_700",
    "floor_700_1024",
    "floor_200_450",
]
TARGETS = {"x1": "ls1.0_log", "x2": "ls2.0_log", "x3": "ls3.0_log"}

CLASSES = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]
MACHINE_TYPES = ["pump", "fan", "compressor", "conveyor_motor"]
SENSOR_MOUNTS = ["bearing_housing", "motor_base"]

CLASS_DISPLAY = {
    "healthy": "Healthy",
    "imbalance": "Imbalance",
    "misalignment": "Misalignment",
    "bearing_fault": "Bearing Fault",
    "looseness": "Looseness",
}

CLASS_SHORT_CODE = {
    "healthy": "OK",
    "imbalance": "1X",
    "misalignment": "2X",
    "bearing_fault": "BRG",
    "looseness": "LSE",
}

CLASS_COLORS = {
    "healthy": "#059669",
    "imbalance": "#D97706",
    "misalignment": "#EA580C",
    "bearing_fault": "#DC2626",
    "looseness": "#B91C1C",
}

MACHINE_LABELS = {
    "pump": "Centrifugal Pump",
    "fan": "Industrial Fan",
    "compressor": "Air Compressor",
    "conveyor_motor": "Conveyor Motor",
}

MOUNT_LABELS = {
    "bearing_housing": "Bearing Housing",
    "motor_base": "Motor Base",
}


# ---------------------------------------------------------------------------
# Feature extraction (exact port from improvements/fd_lib.py — zero torch)
# ---------------------------------------------------------------------------
def _sample_spectrum(S: np.ndarray, freqs_hz: np.ndarray, tol_bins: int = 2, bg_inner: int = 5, bg_outer: int = 12):
    n, n_bins = S.shape
    rows = np.arange(n)[:, None]
    centers = np.round(freqs_hz).astype(np.int32)
    offsets = np.arange(-tol_bins, tol_bins + 1, dtype=np.int32)[None, :]
    idx = np.clip(centers[:, None] + offsets, 1, n_bins - 1)
    peak = S[rows, idx].max(axis=1)
    bg_off = np.concatenate(
        [
            np.arange(-bg_outer, -bg_inner + 1, dtype=np.int32),
            np.arange(bg_inner, bg_outer + 1, dtype=np.int32),
        ]
    )[None, :]
    bg_idx = np.clip(centers[:, None] + bg_off, 1, n_bins - 1)
    bg_med = np.median(S[rows, bg_idx], axis=1)
    snr = peak / (bg_med + 1e-6)
    return peak, snr


def _extract_base_features(X: np.ndarray, df: pd.DataFrame, bearings_df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    cols_meta = [
        "machine_type", "rpm", "load_pct", "power_kw",
        "bearing_model", "sensor_mount", "age_years", "temperature_c",
    ]
    m = df[cols_meta].merge(bearings_df, on="bearing_model", how="left")
    f1 = m["rpm"].values.astype(np.float32) / 60.0

    rms = X.std(axis=1)
    abs_x = np.abs(X)
    mean_abs = abs_x.mean(axis=1)
    peak = abs_x.max(axis=1)
    pos_max = X.max(axis=1)
    neg_max = (-X).max(axis=1)
    p01, p05, p95, p99 = np.percentile(X, [1, 5, 95, 99], axis=1)
    zcr = np.mean(np.diff(np.signbit(X), axis=1), axis=1).astype(np.float32)

    feats: dict[str, Any] = {
        "rms": rms,
        "log_rms": np.log(rms + 1e-6),
        "peak": peak,
        "crest": peak / (rms + 1e-6),
        "kurtosis": stats.kurtosis(X, axis=1),
        "skew": stats.skew(X, axis=1),
        "shape_factor": rms / (mean_abs + 1e-6),
        "impulse_factor": peak / (mean_abs + 1e-6),
        "asym_ratio": np.maximum(pos_max, neg_max) / (np.minimum(pos_max, neg_max) + 1e-6),
        "asym_diff_norm": (pos_max - neg_max) / (rms + 1e-6),
        "p01": p01,
        "p99": p99,
        "tail_ratio": (p99 - p01) / (p95 - p05 + 1e-6),
        "zcr": zcr,
    }

    win = np.hanning(FS).astype(np.float32)
    win /= win.mean()
    A = (np.abs(np.fft.rfft(X * win, axis=1)) / (FS / 2)).astype(np.float32)
    P = A ** 2
    total_pow = P[:, 1:].sum(axis=1) + 1e-12

    bands = [1, 15, 35, 65, 110, 200, 350, 500, 700, 900, 1025]
    for a, b in zip(bands[:-1], bands[1:]):
        e = P[:, a:b].sum(axis=1)
        feats[f"band_log_{a}_{b}"] = np.log(e + 1e-10)
        feats[f"band_frac_{a}_{b}"] = e / total_pow

    feats["hf_lf_ratio"] = np.log((P[:, 450:950].sum(axis=1) + 1e-10) / (P[:, 5:300].sum(axis=1) + 1e-10))

    for name, a, b in [("lf", 10, 400), ("hf", 400, 950)]:
        sub_p = P[:, a:b] + 1e-12
        sub_p_norm = sub_p / sub_p.sum(axis=1, keepdims=True)
        feats[f"spec_ent_{name}"] = -np.sum(sub_p_norm * np.log(sub_p_norm), axis=1)
        feats[f"spec_flat_{name}"] = np.exp(np.mean(np.log(sub_p), axis=1)) / np.mean(sub_p, axis=1)

    for hum in (50.0, 100.0):
        hp, hsnr = _sample_spectrum(A, np.full(n, hum, dtype=np.float32), tol_bins=1)
        feats[f"hum_{int(hum)}_log"] = np.log(hp + 1e-6)
        feats[f"hum_{int(hum)}_norm"] = hp / (rms + 1e-6)
        feats[f"hum_{int(hum)}_snr"] = np.log1p(hsnr)

    A_clean = A.copy()
    A_clean[:, 49:52] = np.median(A[:, 45:56], axis=1, keepdims=True)
    A_clean[:, 99:102] = np.median(A[:, 95:106], axis=1, keepdims=True)

    int_orders = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    half_orders = [0.5, 1.5, 2.5, 3.5, 4.5]
    ord_peaks, ord_snrs = {}, {}
    for o in int_orders + half_orders:
        tol = 2 if o <= 3 else 3
        pk, snr = _sample_spectrum(A, o * f1, tol_bins=tol)
        key = str(o).replace(".", "_")
        ord_peaks[o] = pk
        ord_snrs[o] = snr
        feats[f"ord_{key}_norm"] = pk / (rms + 1e-6)
        feats[f"ord_{key}_log"] = np.log(pk + 1e-6)
        feats[f"ord_{key}_snr"] = np.log1p(snr)

    for o in (1, 2, 3):
        pk_c, snr_c = _sample_spectrum(A_clean, o * f1, tol_bins=2)
        feats[f"ord_{o}_clean_log"] = np.log(pk_c + 1e-6)
        feats[f"ord_{o}_clean_snr"] = np.log1p(snr_c)

    feats["ratio_2x_1x"] = np.log((ord_peaks[2] + 1e-6) / (ord_peaks[1] + 1e-6))
    feats["ratio_3x_1x"] = np.log((ord_peaks[3] + 1e-6) / (ord_peaks[1] + 1e-6))
    feats["ratio_3x_2x"] = np.log((ord_peaks[3] + 1e-6) / (ord_peaks[2] + 1e-6))
    feats["ratio_4x_2x"] = np.log((ord_peaks[4] + 1e-6) / (ord_peaks[2] + 1e-6))

    high_harm_sum = sum(ord_peaks[o] for o in range(4, 11))
    half_sum = sum(ord_peaks[o] for o in half_orders)
    feats["high_harm_sum_norm"] = high_harm_sum / (rms + 1e-6)
    feats["high_harm_vs_1x"] = np.log((high_harm_sum + 1e-6) / (ord_peaks[1] + 1e-6))
    feats["half_sum_norm"] = half_sum / (rms + 1e-6)
    feats["half_vs_1x"] = np.log((half_sum + 1e-6) / (ord_peaks[1] + 1e-6))
    feats["high_harm_snr_mean"] = np.mean([np.log1p(ord_snrs[o]) for o in range(4, 11)], axis=0)
    feats["half_snr_mean"] = np.mean([np.log1p(ord_snrs[o]) for o in half_orders], axis=0)
    feats["half_snr_max"] = np.max([np.log1p(ord_snrs[o]) for o in half_orders], axis=0)
    feats["n_harm_snr_gt3"] = sum((ord_snrs[o] > 3.0).astype(np.float32) for o in range(2, 11))
    feats["n_half_snr_gt25"] = sum((ord_snrs[o] > 2.5).astype(np.float32) for o in half_orders)
    feats["frac_1x"] = (ord_peaks[1] ** 2) / total_pow
    feats["frac_2x3x"] = (ord_peaks[2] ** 2 + ord_peaks[3] ** 2) / total_pow
    feats["non_1x_log_rms"] = np.log(np.sqrt(np.maximum(total_pow - ord_peaks[1] ** 2, 1e-12)))

    feats["dist_2x_50"] = np.abs(2.0 * f1 - 50.0)
    feats["dist_2x_100"] = np.abs(2.0 * f1 - 100.0)
    feats["dist_1x_50"] = np.abs(f1 - 50.0)

    sos = signal.butter(4, [400, 980], btype="bandpass", fs=FS, output="sos")
    X_bp = signal.sosfiltfilt(sos, X, axis=1).astype(np.float32)
    bp_rms = X_bp.std(axis=1)
    feats["bp_rms"] = bp_rms
    feats["bp_log_rms"] = np.log(bp_rms + 1e-6)
    feats["bp_rms_ratio"] = bp_rms / (rms + 1e-6)
    feats["bp_kurtosis"] = stats.kurtosis(X_bp, axis=1)
    feats["bp_crest"] = np.abs(X_bp).max(axis=1) / (bp_rms + 1e-6)

    env = np.abs(signal.hilbert(X_bp, axis=1)).astype(np.float32)
    env -= env.mean(axis=1, keepdims=True)
    env_rms = env.std(axis=1)
    E = (np.abs(np.fft.rfft(env * win, axis=1)) / (FS / 2)).astype(np.float32)

    bpfo = m["bpfo_order"].values.astype(np.float32) * f1
    bpfi = m["bpfi_order"].values.astype(np.float32) * f1
    bsf2 = 2.0 * m["bsf_order"].values.astype(np.float32) * f1
    ftf = m["ftf_order"].values.astype(np.float32) * f1
    bearing_targets = {
        "bpfo_1": (bpfo, 2), "bpfo_2": (2.0 * bpfo, 3), "bpfo_3": (3.0 * bpfo, 4),
        "bpfi_1": (bpfi, 2), "bpfi_2": (2.0 * bpfi, 4),
        "bpfi_sb_m": (bpfi - f1, 2), "bpfi_sb_p": (bpfi + f1, 2),
        "bsf2_1": (bsf2, 2), "bsf2_2": (2.0 * bsf2, 3),
        "bsf2_sb_m": (bsf2 - ftf, 2), "bsf2_sb_p": (bsf2 + ftf, 2),
        "ftf": (ftf, 2), "env_1x": (f1, 2), "env_2x": (2.0 * f1, 2), "env_3x": (3.0 * f1, 2),
    }
    b_snrs, b_norms = [], []
    for name, (freq_arr, tol) in bearing_targets.items():
        pk, snr = _sample_spectrum(E, freq_arr, tol_bins=tol)
        feats[f"env_{name}_norm"] = pk / (env_rms + 1e-6)
        feats[f"env_{name}_snr"] = np.log1p(snr)
        if name in ("bpfo_1", "bpfo_2", "bpfo_3", "bpfi_1", "bpfi_2", "bsf2_1", "bsf2_2"):
            b_snrs.append(snr)
            b_norms.append(pk / (env_rms + 1e-6))

    feats["env_bearing_max_snr"] = np.log1p(np.max(b_snrs, axis=0))
    feats["env_bearing_sum_snr"] = np.sum([np.log1p(s) for s in b_snrs], axis=0)
    feats["env_bearing_max_norm"] = np.max(b_norms, axis=0)
    feats["env_spec_max_med"] = E[:, 3:600].max(axis=1) / (np.median(E[:, 3:600], axis=1) + 1e-6)

    feats["rpm"] = m["rpm"].values.astype(np.float32)
    feats["f1"] = f1
    feats["load_pct"] = m["load_pct"].values.astype(np.float32)
    feats["power_kw"] = m["power_kw"].values.astype(np.float32)
    feats["age_years"] = m["age_years"].values.astype(np.float32)
    feats["temperature_c"] = m["temperature_c"].values.astype(np.float32)
    feats["motor_base"] = (m["sensor_mount"].values == "motor_base").astype(np.float32)
    for ty in MACHINE_TYPES:
        feats[f"mt_{ty}"] = (m["machine_type"].values == ty).astype(np.float32)
    feats["bpfo_order"] = m["bpfo_order"].values.astype(np.float32)
    feats["bpfi_order"] = m["bpfi_order"].values.astype(np.float32)
    feats["bsf_order"] = m["bsf_order"].values.astype(np.float32)
    feats["ftf_order"] = m["ftf_order"].values.astype(np.float32)
    return pd.DataFrame(feats)


def _windowed_spectrum(X: np.ndarray, nfft: int = NFFT) -> np.ndarray:
    w = np.hanning(X.shape[1]).astype(np.float32)
    return (np.abs(sfft.rfft(X * w, n=nfft, axis=1, workers=1)) * (2.0 / w.sum())).astype(np.float32)


def _at(A: np.ndarray, freqs: np.ndarray, half_width: float = 0.5, pad: int = PAD) -> np.ndarray:
    f = np.asarray(freqs)
    one = f.ndim == 1
    if one:
        f = f[:, None]
    off = np.arange(-int(half_width * pad), int(half_width * pad) + 1)
    idx = np.clip(np.rint(f[:, :, None] * pad).astype(np.int64) + off, 0, A.shape[1] - 1)
    out = A[np.arange(len(A))[:, None, None], idx].max(axis=2)
    out = np.where(f < (N / 2 - 1), out, 0.0)
    return out[:, 0] if one else out


def _floor_at(A: np.ndarray, freqs: np.ndarray, pad: int = PAD) -> np.ndarray:
    f = np.asarray(freqs)
    off = np.concatenate([np.arange(-14, -2.9, 0.5), np.arange(3, 14.1, 0.5)])
    idx = np.clip(np.rint((f[:, :, None] + off) * pad).astype(np.int64), pad, A.shape[1] - 1)
    return np.median(A[np.arange(len(A))[:, None, None], idx], axis=2)


def _refine_shaft_hz(A: np.ndarray, f1: np.ndarray) -> np.ndarray:
    ratios = np.linspace(0.993, 1.007, 57)
    k = np.arange(1, 7)
    floor = np.median(A[:, PAD:], axis=1)
    score = np.empty((len(A), len(ratios)), np.float32)
    for j, r in enumerate(ratios):
        amp = _at(A, np.outer(f1 * r, k), half_width=0.07)
        score[:, j] = np.log1p(amp / (3 * floor[:, None])).sum(axis=1)
    score -= 0.02 * np.abs(ratios - 1) / 0.005
    return f1 * ratios[score.argmax(axis=1)]


def _harmonic_decompose(x: np.ndarray, f: float):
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


def _envelope_features(src: np.ndarray, f: np.ndarray, orders: np.ndarray, tag: str, bands):
    n = len(f)
    bpfo, bpfi, bsf, ftf = (orders[:, i] * f for i in range(4))
    faults = {"bpfo": (bpfo, None), "bpfi": (bpfi, f), "bsf": (2 * bsf, ftf)}
    slips = np.linspace(0.975, 1.025, 41)
    out: dict[str, Any] = {}
    best_per_fault = {k: np.zeros(n) for k in faults}
    for lo, hi in bands:
        sos = signal.butter(4, [lo, min(hi, 1020)], btype="bandpass", fs=FS, output="sos")
        bp = signal.sosfiltfilt(sos, src, axis=1).astype(np.float32)
        env = np.abs(signal.hilbert(bp, axis=1)).astype(np.float32)
        key = f"{tag}{lo}"
        bp_rms = bp.std(axis=1) + 1e-9
        out[f"{key}_log_rms"] = np.log(bp_rms)
        out[f"{key}_kurt"] = stats.kurtosis(bp, axis=1)
        out[f"{key}_crest"] = np.abs(bp).max(axis=1) / bp_rms
        out[f"{key}_env_cv"] = env.std(axis=1) / (env.mean(axis=1) + 1e-9)
        sq = env ** 2
        sq -= sq.mean(axis=1, keepdims=True)
        for kind, e in (("env", env - env.mean(axis=1, keepdims=True)), ("sq", sq)):
            E = _windowed_spectrum(e)
            med = np.median(E[:, 3 * PAD:700 * PAD], axis=1) + 1e-12
            total = np.sqrt((e ** 2).mean(axis=1)) + 1e-12
            for name, (ff, mod) in faults.items():
                score = np.empty((n, len(slips)), np.float32)
                for j, s in enumerate(slips):
                    amp = _at(E, np.outer(ff * s, [1, 2, 3]), half_width=0.4)
                    score[:, j] = np.log1p(amp / med[:, None]).sum(axis=1)
                j = score.argmax(axis=1)
                s = slips[j]
                a = _at(E, np.outer(ff * s, [1, 2, 3, 4]), half_width=0.4)
                pre = f"{key}_{kind}_{name}"
                out[f"{pre}_score"] = score.max(axis=1)
                out[f"{pre}_slip"] = s
                for h in range(3):
                    out[f"{pre}_h{h + 1}"] = a[:, h] / med
                out[f"{pre}_depth"] = a[:, 0] / total
                if mod is not None:
                    sb = _at(E, np.stack([ff * s - mod, ff * s + mod, 2 * ff * s - mod, 2 * ff * s + mod], 1), 0.6)
                    out[f"{pre}_sb"] = sb.mean(axis=1) / med
                    out[f"{pre}_mod"] = _at(E, mod, 0.6) / med
                best_per_fault[name] = np.maximum(best_per_fault[name], score.max(axis=1))
            for o in (1, 2, 3):
                out[f"{key}_{kind}_shaft{o}"] = _at(E, o * f, 0.5) / med
            lo_i, hi_i = 15 * PAD, 600 * PAD
            pk = E[:, lo_i:hi_i].argmax(axis=1) + lo_i
            fpk = pk / PAD
            out[f"{key}_{kind}_peak_snr"] = E[np.arange(n), pk] / med
            out[f"{key}_{kind}_peak_order"] = fpk / f
            dist = [np.abs(fpk / (h * ff) - 1) for ff, _ in faults.values() for h in (1, 2, 3)]
            out[f"{key}_{kind}_peak_fault_dist"] = np.min(dist, axis=0)
        e = env - env.mean(axis=1, keepdims=True)
        spec = sfft.rfft(e, n=2 * N, axis=1, workers=1)
        ac = sfft.irfft(np.abs(spec) ** 2, axis=1, workers=1)[:, :N // 2]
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
            out[f"{key}_ac_{name}"] = best
    for k, v in best_per_fault.items():
        out[f"{tag}_best_{k}"] = v
    out[f"{tag}_best_any"] = np.max(list(best_per_fault.values()), axis=0)
    return out


def _burst_features(resid: np.ndarray, f: np.ndarray, orders: np.ndarray):
    sos = signal.butter(4, [450, 950], btype="bandpass", fs=FS, output="sos")
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, resid, axis=1), axis=1))
    n = len(f)
    names = ["count", "mean_h", "max_h", "match_bpfo", "match_bpfi", "match_bsf", "gap_cv"]
    out = np.zeros((n, len(names)), np.float32)
    for i in range(n):
        e = env[i]
        med = np.median(e) + 1e-12
        ff = np.array([orders[i, 0], orders[i, 1], 2 * orders[i, 2]]) * f[i]
        pk, prop = signal.find_peaks(e, height=3.0 * med, distance=max(int(0.6 * FS / ff.max()), 4))
        if len(pk) == 0:
            continue
        h = prop["peak_heights"] / med
        out[i, :3] = len(pk), h.mean(), h.max()
        if len(pk) > 1:
            d = np.abs((pk[:, None] - pk[None, :])[np.triu_indices(len(pk), 1)[::-1]] / FS)
            for j in range(3):
                cyc = d * ff[j]
                near = (np.abs(cyc - np.rint(cyc)) < 0.08) & (np.rint(cyc) >= 1) & (cyc < 4.5)
                out[i, 3 + j] = near.sum() / len(pk)
            gaps = np.diff(pk)
            out[i, 6] = gaps.std() / gaps.mean()
    return {f"burst_{nm}": out[:, j] for j, nm in enumerate(names)}


def _extract_v2(X: np.ndarray, df: pd.DataFrame, bearings_df: pd.DataFrame) -> pd.DataFrame:
    X = X.astype(np.float32)
    X = X - X.mean(axis=1, keepdims=True)
    m = df.merge(bearings_df, on="bearing_model", how="left")
    orders = m[["bpfo_order", "bpfi_order", "bsf_order", "ftf_order"]].values
    tach = m["rpm"].values / 60.0
    A = _windowed_spectrum(X)
    f = _refine_shaft_hz(A, tach)
    ft: dict[str, Any] = {}

    rms = X.std(axis=1) + 1e-9
    ft["log_rms"] = np.log(rms)
    ft["crest"] = np.abs(X).max(axis=1) / rms
    ft["kurt"] = stats.kurtosis(X, axis=1)
    ft["skew"] = stats.skew(X, axis=1)
    q = np.percentile(X, [1, 10, 50, 90, 99], axis=1)
    for name, v in zip(["p01", "p10", "p50", "p90", "p99"], q):
        ft[name] = v / rms
    ft["zcr"] = np.mean(np.diff(np.signbit(X), axis=1), axis=1)

    freqs = np.outer(f, ORDERS)
    amp = _at(A, freqs, half_width=0.4)
    flo = _floor_at(A, freqs) + 1e-12
    for j, o in enumerate(ORDERS):
        ft[f"o{o}_log"] = np.log(amp[:, j] + 1e-6)
        ft[f"o{o}_snr"] = np.log1p(amp[:, j] / flo[:, j])
        ft[f"o{o}_rel"] = amp[:, j] / rms

    n = len(X)
    c_amp = np.zeros((n, len(ORDERS)), np.float32)
    phase = np.zeros((n, 6), np.float32)
    shaft = np.zeros_like(X)
    resid = np.zeros_like(X)
    for i in range(n):
        c_i, s_i, r_i = _harmonic_decompose(X[i].astype(np.float64), float(f[i]))
        c_amp[i, :len(c_i)] = np.abs(c_i)
        shaft[i], resid[i] = s_i, r_i
        i1 = ORDERS.index(1)
        for j, o in enumerate((2, 3, 4)):
            if ORDERS.index(o) < len(c_i):
                d = np.angle(c_i[ORDERS.index(o)]) - o * np.angle(c_i[i1])
                phase[i, 2 * j], phase[i, 2 * j + 1] = np.cos(d), np.sin(d)

    c = {o: c_amp[:, j] for j, o in enumerate(ORDERS)}
    for o in ORDERS:
        ft[f"ls{o}_log"] = np.log(c[o] + 1e-5)
    for j in range(phase.shape[1]):
        ft[f"phase{j}"] = phase[:, j]
    eps = 1e-5
    ints = [o for o in ORDERS if o == int(o)]
    halves = [o for o in ORDERS if o != int(o)]
    for a, b in [(2, 1), (3, 1), (3, 2), (4, 2), (0.5, 1)]:
        ft[f"r{a}_{b}"] = np.log((c[a] + eps) / (c[b] + eps))
    for name, group in [("h2_4", [2, 3, 4]), ("h4_12", [o for o in ints if o >= 4]), ("half", halves)]:
        s = np.sqrt(sum(c[o] ** 2 for o in group))
        ft[f"{name}_log"] = np.log(s + eps)
        ft[f"{name}_vs1"] = np.log((s + eps) / (c[1] + eps))
    ft["n_int_snr4"] = sum((amp[:, ORDERS.index(o)] > 4 * flo[:, ORDERS.index(o)]).astype(float) for o in ints[1:])
    ft["n_half_snr4"] = sum((amp[:, ORDERS.index(o)] > 4 * flo[:, ORDERS.index(o)]).astype(float) for o in halves)
    for name, s in [("shaft", shaft), ("resid", resid)]:
        sd = s.std(axis=1) + 1e-9
        ft[f"{name}_log_rms"] = np.log(sd)
        ft[f"{name}_frac"] = sd / rms
        ft[f"{name}_skew"] = stats.skew(s, axis=1)
        ft[f"{name}_kurt"] = stats.kurtosis(s, axis=1)
        ft[f"{name}_asym"] = np.log((s.max(axis=1) + 1e-9) / (-s.min(axis=1) + 1e-9))
        ft[f"{name}_crest"] = np.abs(s).max(axis=1) / sd

    for hum in (50.0, 100.0):
        ft[f"hum{int(hum)}_log"] = np.log(_at(A, np.full(len(f), hum), 0.3) + 1e-6)
    for k, o in [(50.0, 1), (50.0, 2), (100.0, 2), (100.0, 1)]:
        ft[f"dist_{o}x_{int(k)}"] = np.minimum(np.abs(o * f - k), 10)
    R = _windowed_spectrum(resid, nfft=N).copy()
    lf = R[:, 5:400].copy()
    for t in range(3):
        j = lf.argmax(axis=1)
        v = lf[np.arange(len(f)), j]
        ft[f"tone{t}_rel"] = v / rms
        ft[f"tone{t}_order"] = (j + 5) / f
        for d in range(-3, 4):
            lf[np.arange(len(f)), np.clip(j + d, 0, lf.shape[1] - 1)] = 0
    P = R ** 2
    for a, b in zip([1, 60, 200, 400, 500, 700, 900], [60, 200, 400, 500, 700, 900, 1025]):
        ft[f"rband_{a}"] = np.log(P[:, a:b].sum(axis=1) + 1e-10)

    ft.update(_envelope_features(resid, f, orders, "e", ENV_BANDS))
    ft.update(_burst_features(resid, f, orders))

    ft["f1"] = f
    ft["tach_dev"] = f / tach - 1
    for col in ["load_pct", "power_kw", "age_years", "temperature_c"]:
        ft[col] = m[col].values
    ft["machine_type"] = m["machine_type"].map({"pump": 0, "fan": 1, "compressor": 2, "conveyor_motor": 3}).values
    ft["motor_base"] = (m["sensor_mount"] == "motor_base").astype(int).values
    b_map = {b: i for i, b in enumerate(bearings_df["bearing_model"].astype(str))}
    ft["bearing"] = m["bearing_model"].astype(str).map(b_map).values
    ft["o1_load_adj"] = ft["ls1.0_log"] - 0.006 * m["load_pct"].values
    return pd.DataFrame(ft).astype(np.float32).replace([np.inf, -np.inf], np.nan)


def _floor_features(X: np.ndarray) -> pd.DataFrame:
    A = _windowed_spectrum(X.astype(np.float32) - X.mean(axis=1, keepdims=True).astype(np.float32), nfft=N)
    L = np.log(A + 1e-6)
    out = {}
    for a, b in [(3, 1024), (5, 150), (150, 400), (400, 700), (700, 1024), (200, 450)]:
        out[f"floor_{a}_{b}"] = np.median(L[:, a:b], axis=1)
    return pd.DataFrame(out).astype(np.float32)


def _add_gain_relative(F: pd.DataFrame, floors: pd.DataFrame) -> pd.DataFrame:
    F = pd.concat([F.reset_index(drop=True), floors], axis=1)
    new = {}
    levels = {
        "o1": F["ls1.0_log"], "o2": F["ls2.0_log"], "o3": F["ls3.0_log"], "rms": F["log_rms"],
        "shaft": F["shaft_log_rms"], "resid": F["resid_log_rms"], "hi": F["h4_12_log"], "half": F["half_log"],
        "tone0": np.log(F["tone0_rel"] + 1e-6) + F["log_rms"], "hum50": F["hum50_log"],
    }
    for name, v in levels.items():
        for fl in ["floor_3_1024", "floor_5_150", "floor_700_1024"]:
            new[f"{name}_vs_{fl}"] = v - F[fl]
    return pd.concat([F, pd.DataFrame(new).astype(np.float32)], axis=1)


def extract_634_features(X: np.ndarray, df: pd.DataFrame, bearings_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the exact 634 base physics features for 1 or more machines."""
    X2d = np.atleast_2d(np.asarray(X, dtype=np.float32))
    df = df.reset_index(drop=True).copy()
    df["bearing_model"] = df["bearing_model"].astype(str)
    bdf = bearings_df.copy()
    bdf["bearing_model"] = bdf["bearing_model"].astype(str)
    new = _extract_v2(X2d, df, bdf)
    new = _add_gain_relative(new, _floor_features(X2d))
    old = _extract_base_features(X2d, df, bdf).add_prefix("b_").reset_index(drop=True)
    return pd.concat([new, old], axis=1).astype(np.float32)


def design_healthy_matrix(F: pd.DataFrame, extra: list[str]) -> np.ndarray:
    group = (F["machine_type"] * 2 + F["motor_base"]).astype(int).values
    G = np.eye(8, dtype=np.float32)[group]
    load = (F["load_pct"].values / 100.0)[:, None]
    lf = np.log(np.maximum(F["f1"].values, 1e-3))[:, None]
    cont = F[FLOORS + extra].values
    return np.concatenate([G, G * load, G * lf, cont, F[["age_years", "temperature_c"]].values / 10.0], axis=1)


def fit_healthy_ridges(F_train: pd.DataFrame, healthy_mask: np.ndarray) -> dict[str, tuple[str, list[str], Ridge]]:
    models: dict[str, tuple[str, list[str], Ridge]] = {}
    for name, col in TARGETS.items():
        others = [c for k, c in TARGETS.items() if k != name]
        for tag, extra in (("a", others), ("b", [])):
            Z = design_healthy_matrix(F_train, extra)
            m = Ridge(alpha=1.0).fit(Z[healthy_mask], F_train[col].values[healthy_mask])
            models[f"excess_{name}{tag}"] = (col, extra, m)
    for name, only in (("x1_from2", "ls2.0_log"), ("x2_from1", "ls1.0_log")):
        col = TARGETS[name[:2]]
        Z = design_healthy_matrix(F_train, [only])
        m = Ridge(alpha=1.0).fit(Z[healthy_mask], F_train[col].values[healthy_mask])
        models[f"excess_{name}"] = (col, [only], m)
    return models


def apply_healthy_ridges(F: pd.DataFrame, ridges: dict[str, tuple[str, list[str], Ridge]]) -> pd.DataFrame:
    out = {}
    for feat_name, (col, extra, model) in ridges.items():
        Z = design_healthy_matrix(F, extra)
        out[feat_name] = (F[col].values - model.predict(Z)).astype(np.float32)
    return pd.concat([F.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# ---------------------------------------------------------------------------
# Artifact loading & inference
# ---------------------------------------------------------------------------
def load_bundle(model_dir: Path = MODEL_DIR) -> dict[str, Any]:
    meta = joblib.load(model_dir / "bundle_meta.joblib")
    lgb_model = lgb.Booster(model_file=str(model_dir / "lgb_v5.txt"))
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(model_dir / "xgb_v5.json"))
    bearings = pd.read_csv(DATA_DIR / "bearings.csv")
    bearings["bearing_model"] = bearings["bearing_model"].astype(str)
    return {
        "lgb": lgb_model,
        "xgb": xgb_model,
        "ridges": meta["ridges"],
        "features": meta["features"],
        "classes": meta["classes"],
        "offsets": np.asarray(meta["offsets"], dtype=np.float64),
        "cv_metrics": meta["cv_metrics"],
        "confusion": np.asarray(meta["confusion"], dtype=int),
        "feature_importance": meta["feature_importance"],
        "bearings": bearings,
    }


def predict_from_642(G: pd.DataFrame, bundle: dict[str, Any], use_offsets: bool = True) -> dict[str, Any]:
    X = G[bundle["features"]].astype(np.float32)
    p_lgb = np.asarray(bundle["lgb"].predict(X), dtype=np.float64)
    p_xgb = np.asarray(bundle["xgb"].predict_proba(X), dtype=np.float64)
    p_ens = 0.5 * (p_lgb + p_xgb)
    w = bundle["offsets"] if use_offsets else np.zeros(len(bundle["classes"]))
    adj_idx = (np.log(p_ens + 1e-9) + w).argmax(axis=1)
    classes = bundle["classes"]
    return {
        "p_lgb": p_lgb,
        "p_xgb": p_xgb,
        "p_ens": p_ens,
        "pred_idx": adj_idx,
        "pred_label": [classes[i] for i in adj_idx],
    }


def predict_single_signal(
    x: np.ndarray,
    meta_row: dict[str, Any],
    bundle: dict[str, Any],
    use_offsets: bool = True,
) -> dict[str, Any]:
    df = pd.DataFrame([meta_row])
    F634 = extract_634_features(x[None, :], df, bundle["bearings"])
    G642 = apply_healthy_ridges(F634, bundle["ridges"])
    out = predict_from_642(G642, bundle, use_offsets=use_offsets)
    out["features_row"] = G642.iloc[0]
    return out


# ---------------------------------------------------------------------------
# Signal diagnostics for plots (waveform, FFT, Hilbert envelope spectrum)
# ---------------------------------------------------------------------------
def compute_signal_diagnostics(x: np.ndarray, rpm: float, bearing_row: dict[str, Any]) -> dict[str, Any]:
    sig = np.asarray(x, dtype=np.float32)
    sig = sig - sig.mean()
    t = np.arange(len(sig)) / FS
    f1 = rpm / 60.0

    # Windowed FFT (1 Hz bins)
    win = np.hanning(len(sig)).astype(np.float32)
    win /= win.mean()
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / FS)
    fft_amp = (np.abs(np.fft.rfft(sig * win)) / (len(sig) / 2)).astype(np.float32)

    # Envelope spectrum (bandpass 400-980 Hz + Hilbert)
    sos = signal.butter(4, [400, 980], btype="bandpass", fs=FS, output="sos")
    bp = signal.sosfiltfilt(sos, sig).astype(np.float32)
    env = np.abs(signal.hilbert(bp)).astype(np.float32)
    env_ac = env - env.mean()
    env_amp = (np.abs(np.fft.rfft(env_ac * win)) / (len(sig) / 2)).astype(np.float32)

    rms = float(sig.std())
    peak = float(np.abs(sig).max())
    crest = peak / (rms + 1e-6)
    kurt = float(stats.kurtosis(sig))
    bp_kurt = float(stats.kurtosis(bp))

    # Order peaks 1X..6X
    order_amps = {}
    for o in (1, 2, 3, 4, 5, 6):
        c = int(round(o * f1))
        lo, hi = max(1, c - 2), min(len(fft_amp) - 1, c + 2)
        order_amps[o] = float(fft_amp[lo:hi + 1].max())

    bpfo_hz = float(bearing_row["bpfo_order"]) * f1
    bpfi_hz = float(bearing_row["bpfi_order"]) * f1
    bsf2_hz = 2.0 * float(bearing_row["bsf_order"]) * f1

    return {
        "t": t,
        "sig": sig,
        "freqs": freqs,
        "fft_amp": fft_amp,
        "env_amp": env_amp,
        "f1": f1,
        "rms": rms,
        "peak": peak,
        "crest": crest,
        "kurt": kurt,
        "bp_kurt": bp_kurt,
        "order_amps": order_amps,
        "bpfo_hz": bpfo_hz,
        "bpfi_hz": bpfi_hz,
        "bsf2_hz": bsf2_hz,
    }


def apply_fault_injection(
    base_signal: np.ndarray,
    rpm: float,
    bearing_row: dict[str, Any],
    amp_1x: float = 0.0,
    amp_2x: float = 0.0,
    bearing_imp: float = 0.0,
    looseness_harm: float = 0.0,
    extra_noise: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Overlay physically meaningful fault components onto a vibration signal."""
    t = np.arange(FS, dtype=np.float64) / FS
    f1 = rpm / 60.0
    rng = np.random.default_rng(seed)
    x = np.asarray(base_signal, dtype=np.float64).copy()

    if amp_1x > 0:
        x += amp_1x * np.sin(2 * np.pi * f1 * t + 0.4)
    if amp_2x > 0:
        x += amp_2x * (0.45 * np.sin(2 * np.pi * f1 * t + 0.2) + 1.0 * np.sin(2 * np.pi * 2 * f1 * t + 0.9) + 0.4 * np.sin(2 * np.pi * 3 * f1 * t + 1.7))
    if bearing_imp > 0:
        bpfo = float(bearing_row["bpfo_order"]) * f1
        period = 1.0 / max(bpfo, 1.0)
        imp = np.zeros_like(t)
        f_ring = 680.0
        for k in range(int(bpfo) + 2):
            t0 = k * period
            mask = t >= t0
            dt = t[mask] - t0
            imp[mask] += np.exp(-dt * 190.0) * np.sin(2 * np.pi * f_ring * dt)
        x += bearing_imp * imp
    if looseness_harm > 0:
        for h in range(2, 10):
            if h * f1 < 980:
                x += (looseness_harm / (0.65 * h)) * np.sin(2 * np.pi * h * f1 * t + rng.uniform(0, 2 * np.pi))
        for ho in (0.5, 1.5, 2.5):
            if ho * f1 < 980:
                x += (looseness_harm * 0.35) * np.sin(2 * np.pi * ho * f1 * t + rng.uniform(0, 2 * np.pi))
    if extra_noise > 0:
        x += rng.normal(0.0, extra_noise, size=FS)
    return x.astype(np.float32)


def machine_schematic_svg(machine_type: str, fault: str, sensor_mount: str) -> str:
    """Clean technical blueprint SVG schematic for the selected factory asset."""
    color = CLASS_COLORS.get(fault, "#475467")
    status_bg = {
        "healthy": "#ECFDF3",
        "imbalance": "#FFFBEB",
        "misalignment": "#FFF7ED",
        "bearing_fault": "#FEF2F2",
        "looseness": "#FEF2F2",
    }.get(fault, "#F8FAFC")

    # Fault overlay highlights (tasteful precision instrumentation cues)
    fault_fx = ""
    if fault == "healthy":
        fault_fx = f'<circle cx="290" cy="86" r="14" fill="none" stroke="{color}" stroke-width="1.6" stroke-dasharray="3 3" opacity="0.7"/>'
    elif fault == "imbalance":
        fault_fx = (
            f'<circle cx="255" cy="86" r="24" fill="{color}" opacity="0.10" class="fd-pulse"/>'
            f'<path d="M234 74 C244 62, 266 62, 276 74" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
            f'<path d="M234 98 C244 110, 266 110, 276 98" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
            f'<text x="255" y="128" text-anchor="middle" font-size="9.5" font-weight="700" fill="{color}">1X WOBBLE</text>'
        )
    elif fault == "misalignment":
        fault_fx = (
            f'<rect x="195" y="64" width="18" height="44" rx="3" fill="{color}" opacity="0.14" class="fd-pulse"/>'
            f'<line x1="204" y1="54" x2="204" y2="118" stroke="{color}" stroke-width="1.8" stroke-dasharray="4 3"/>'
            f'<path d="M188 57 L199 57 M209 115 L220 115" stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
            f'<text x="204" y="47" text-anchor="middle" font-size="9.5" font-weight="700" fill="{color}">2X OFFSET</text>'
        )
    elif fault == "bearing_fault":
        fault_fx = (
            f'<circle cx="174" cy="86" r="21" fill="{color}" opacity="0.14" class="fd-pulse"/>'
            f'<circle cx="174" cy="86" r="14" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<text x="174" y="129" text-anchor="middle" font-size="9.5" font-weight="700" fill="{color}">IMPACT</text>'
        )
    elif fault == "looseness":
        fault_fx = (
            f'<path d="M78 134 L84 128 L90 134 M142 134 L148 128 L154 134 M276 134 L282 128 L288 134" '
            f'fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" class="fd-pulse"/>'
            f'<text x="186" y="148" text-anchor="middle" font-size="9.5" font-weight="700" fill="{color}">BASE RATTLE</text>'
        )

    # Sensor dot position matches sensor_mount
    sx, sy = (174, 59) if sensor_mount == "bearing_housing" else (112, 128)
    sensor_svg = (
        f'<line x1="{sx}" y1="{sy}" x2="{sx}" y2="{sy - 16 if sensor_mount == "bearing_housing" else sy + 14}" stroke="#1E293B" stroke-width="1.6"/>'
        f'<rect x="{sx - 5}" y="{sy - 22 if sensor_mount == "bearing_housing" else sy + 10}" width="10" height="8" rx="1.5" fill="#1E293B"/>'
        f'<circle cx="{sx}" cy="{sy}" r="3.5" fill="{color}" stroke="#FFFFFF" stroke-width="1.4"/>'
    )

    # Driven unit geometry per machine_type
    if machine_type == "pump":
        driven_unit = (
            '<path d="M232 108 L232 64 C232 54, 278 54, 278 64 L278 108 Z" fill="#F1F5F9" stroke="#334155" stroke-width="1.8"/>'
            '<rect x="247" y="34" width="16" height="22" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.6"/>'
            '<rect x="278" y="76" width="22" height="20" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.6"/>'
            '<circle cx="255" cy="86" r="15" fill="#FFFFFF" stroke="#475569" stroke-width="1.5"/>'
            '<circle cx="255" cy="86" r="4" fill="#334155"/>'
        )
    elif machine_type == "fan":
        driven_unit = (
            '<circle cx="258" cy="86" r="34" fill="#F1F5F9" stroke="#334155" stroke-width="1.8"/>'
            '<path d="M258 86 L248 60 A28 28 0 0 1 268 60 Z" fill="#CBD5E1" stroke="#475569" stroke-width="1.1"/>'
            '<path d="M258 86 L284 76 A28 28 0 0 1 284 96 Z" fill="#CBD5E1" stroke="#475569" stroke-width="1.1"/>'
            '<path d="M258 86 L268 112 A28 28 0 0 1 248 112 Z" fill="#CBD5E1" stroke="#475569" stroke-width="1.1"/>'
            '<path d="M258 86 L232 96 A28 28 0 0 1 232 76 Z" fill="#CBD5E1" stroke="#475569" stroke-width="1.1"/>'
            '<circle cx="258" cy="86" r="7" fill="#FFFFFF" stroke="#334155" stroke-width="1.6"/>'
        )
    elif machine_type == "compressor":
        driven_unit = (
            '<rect x="228" y="54" width="66" height="62" rx="6" fill="#F1F5F9" stroke="#334155" stroke-width="1.8"/>'
            '<line x1="242" y1="54" x2="242" y2="116" stroke="#94A3B8" stroke-width="1.4"/>'
            '<line x1="254" y1="54" x2="254" y2="116" stroke="#94A3B8" stroke-width="1.4"/>'
            '<line x1="266" y1="54" x2="266" y2="116" stroke="#94A3B8" stroke-width="1.4"/>'
            '<line x1="278" y1="54" x2="278" y2="116" stroke="#94A3B8" stroke-width="1.4"/>'
            '<rect x="243" y="39" width="36" height="15" rx="3" fill="#E2E8F0" stroke="#334155" stroke-width="1.5"/>'
        )
    else:  # conveyor_motor
        driven_unit = (
            '<rect x="228" y="70" width="76" height="32" rx="16" fill="#F1F5F9" stroke="#334155" stroke-width="1.8"/>'
            '<circle cx="244" cy="86" r="10" fill="#E2E8F0" stroke="#334155" stroke-width="1.4"/>'
            '<circle cx="288" cy="86" r="10" fill="#E2E8F0" stroke="#334155" stroke-width="1.4"/>'
            '<line x1="244" y1="76" x2="288" y2="76" stroke="#475569" stroke-width="1.4"/>'
            '<line x1="244" y1="96" x2="288" y2="96" stroke="#475569" stroke-width="1.4"/>'
        )

    return (
        f'<svg viewBox="0 0 340 160" width="100%" height="148" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:{status_bg}; border:1px solid #E2E8F0; border-radius:8px; display:block;">'
        # Subtle engineering grid
        '<defs><pattern id="fdgrid" width="20" height="20" patternUnits="userSpaceOnUse">'
        '<path d="M 20 0 L 0 0 0 20" fill="none" stroke="#CBD5E1" stroke-width="0.45" opacity="0.55"/>'
        '</pattern></defs>'
        '<rect width="340" height="160" fill="url(#fdgrid)"/>'
        # Base plate & mounting bolts
        '<rect x="52" y="124" width="256" height="10" rx="2" fill="#CBD5E1" stroke="#334155" stroke-width="1.6"/>'
        '<rect x="78" y="120" width="12" height="5" fill="#475569"/>'
        '<rect x="142" y="120" width="12" height="5" fill="#475569"/>'
        '<rect x="276" y="120" width="12" height="5" fill="#475569"/>'
        # Motor body (left)
        '<rect x="64" y="54" width="90" height="64" rx="5" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.8"/>'
        '<line x1="78" y1="64" x2="140" y2="64" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="78" y1="74" x2="140" y2="74" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="78" y1="98" x2="140" y2="98" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="78" y1="108" x2="140" y2="108" stroke="#94A3B8" stroke-width="1.6"/>'
        '<rect x="92" y="42" width="34" height="12" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.4"/>'
        '<rect x="52" y="64" width="12" height="44" rx="3" fill="#CBD5E1" stroke="#334155" stroke-width="1.5"/>'
        # Shaft & bearing housing
        '<rect x="154" y="80" width="78" height="12" fill="#94A3B8" stroke="#1E293B" stroke-width="1.4"/>'
        '<rect x="163" y="66" width="22" height="40" rx="3" fill="#E2E8F0" stroke="#334155" stroke-width="1.6"/>'
        '<rect x="168" y="106" width="12" height="18" fill="#CBD5E1" stroke="#334155" stroke-width="1.4"/>'
        # Coupling
        '<rect x="197" y="71" width="14" height="30" rx="2" fill="#475569" stroke="#1E293B" stroke-width="1.4"/>'
        # Driven unit
        f'{driven_unit}'
        # Fault highlight + sensor
        f'{fault_fx}'
        f'{sensor_svg}'
        # Minimal labels
        '<text x="109" y="90" text-anchor="middle" font-size="8.5" font-weight="600" fill="#475569">MOTOR</text>'
        '<text x="18" y="18" font-size="8.5" font-weight="700" fill="#64748B" letter-spacing="0.06em">2048 HZ · 1S</text>'
        '</svg>'
    )
