"""Phase 3 interactive showcase helpers for Factory Doctor.

Includes:
- Real vibration sonification (explicitly transformed WAV audio, never direct machine sound)
- Baseline vs Injected difference calculations (waveform, FFT, envelope, metric deltas)
- Real two-asset comparison with metadata-difference transparency
- Centralized EN / ID bilingual dictionary (technical terms preserved)
"""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

import fd_core

AUDIO_FS_TARGET = 44100  # Standard browser/OS-universal WAV sample rate (Hz)

SONIFICATION_DISCLAIMER_EN = (
    "Sonified Vibration Signal — This audio is a transformed representation of the 2,048 Hz "
    "vibration signal (DC-removed, looped, pitch-shifted upward into the speaker-audible range, "
    "and resampled to 44.1 kHz WAV), NOT a direct recording of the machine's actual audible sound."
)
SONIFICATION_DISCLAIMER_ID = (
    "Sinyal Getaran Tersonifikasi — Audio ini adalah representasi transformasi dari sinyal "
    "getaran 2.048 Hz (DC dihapus, diulang, digeser nadanya ke rentang yang terdengar di speaker, "
    "dan di-resample ke WAV 44,1 kHz), BUKAN rekaman suara asli mesin di lapangan."
)

# ---------------------------------------------------------------------------
# Centralized Bilingual Dictionary (EN / ID)
# Keep standard technical terms unchanged (RMS, FFT, BPFO, BPFI, 2×BSF, etc.).
# ---------------------------------------------------------------------------
I18N: dict[str, dict[str, str]] = {
    "subtitle": {
        "en": "Industrial Condition Intelligence · 50/50 LightGBM + XGBoost",
        "id": "Inteligensi Kondisi Industri · 50/50 LightGBM + XGBoost",
    },
    "nav_monitor": {"en": "Machine Monitor", "id": "Monitor Mesin"},
    "nav_lab": {"en": "Fault Injection Lab", "id": "Lab Injeksi Fault"},
    "nav_batch": {"en": "Batch & Model Health", "id": "Batch & Kesehatan Model"},
    "mon_lead": {
        "en": "Inspect real factory vibration signals, active fault location, and LightGBM + XGBoost consensus.",
        "id": "Inspeksi sinyal getaran mesin nyata, lokasi gangguan aktif, dan konsensus LightGBM + XGBoost.",
    },
    "lab_lead": {
        "en": "Start from a healthy machine or upload a 2,048-sample signal, inject physical fault harmonics, compare assets, and listen to sonified vibration.",
        "id": "Mulai dari mesin sehat atau unggah sinyal 2.048 sampel, injeksikan harmonik fault fisik, bandingkan aset, dan dengarkan getaran tersonifikasi.",
    },
    "batch_lead": {
        "en": "Screen a fleet batch, export CSV reports, or verify 5-fold LightGBM + XGBoost validation metrics and failure analysis.",
        "id": "Pindai batch armada, ekspor laporan CSV, atau verifikasi metrik validasi 5-fold LightGBM + XGBoost serta analisis kegagalan.",
    },
    "card_schematic": {"en": "Asset Schematic & Telemetry", "id": "Skema Aset & Telemetri"},
    "card_diag": {"en": "Diagnosis & Consensus", "id": "Diagnosis & Konsensus"},
    "card_diag_sum": {"en": "Diagnostic Summary", "id": "Ringkasan Diagnostik"},
    "card_scope": {"en": "Interactive Signal Scope", "id": "Osiloskop Sinyal Interaktif"},
    "card_health": {"en": "Machine Health Index", "id": "Indeks Kesehatan Mesin"},
    "card_priority": {"en": "Maintenance Priority", "id": "Prioritas Pemeliharaan"},
    "btn_explain": {"en": "Explain This Diagnosis", "id": "Jelaskan Diagnosis Ini"},
    "btn_random": {"en": "Random", "id": "Acak"},
    "lbl_asset_status": {"en": "Asset Status", "id": "Status Aset"},
    "lbl_demo_env": {"en": "Demo Environment", "id": "Lingkungan Demo"},
    "lbl_dataset": {"en": "Dataset", "id": "Dataset"},
    "lbl_machine_type": {"en": "Machine type", "id": "Tipe mesin"},
    "lbl_asset_id": {"en": "Asset ID (first 250 matching)", "id": "ID Aset (250 pertama)"},
    "lbl_detected": {"en": "Detected Condition", "id": "Kondisi Terdeteksi"},
    "lbl_dominant": {"en": "Dominant Indicator", "id": "Indikator Dominan"},
    "lbl_evidence": {"en": "Supporting Signal Evidence", "id": "Bukti Sinyal Pendukung"},
    "lbl_action": {"en": "Suggested Inspection Action", "id": "Saran Tindakan Inspeksi"},
    "lbl_conf_note": {
        "en": "Model confidence reflects class probability on this 1.0 s window — not overall machine health or Remaining Useful Life (RUL).",
        "id": "Kepercayaan model mencerminkan probabilitas kelas pada jendela 1,0 dtk ini — bukan kesehatan mesin keseluruhan atau RUL.",
    },
    "lbl_health_disc": {
        "en": "Heuristic Condition Index — Not a validated RUL estimate",
        "id": "Indeks Kondisi Heuristik — Bukan estimasi RUL tervalidasi",
    },
    "lbl_prio_disc": {
        "en": "Rule-based screening priority on a single 1.0 s window — actual maintenance decisions require physical engineering inspection and operational context.",
        "id": "Prioritas penyaringan berbasis aturan pada 1 jendela 1,0 dtk — keputusan perawatan nyata memerlukan inspeksi teknis fisik dan konteks operasi.",
    },
    "lbl_explain_disc": {
        "en": "Native exact TreeSHAP margin contributions for this single machine — not causal physical proof. LightGBM and XGBoost use different margin scales and are reported separately.",
        "id": "Kontribusi margin TreeSHAP eksak untuk mesin ini — bukan bukti kausal fisik. Skala margin LightGBM dan XGBoost berbeda dan ditampilkan terpisah.",
    },
    "lbl_excess_exp": {
        "en": "Why Excess Features Matter — Healthy Baseline Residual Breakdown",
        "id": "Mengapa Fitur Excess Penting — Rincian Residual Baseline Sehat",
    },
    "lab_controls": {"en": "Fault Injection Controls", "id": "Kontrol Injeksi Fault"},
    "lab_response": {"en": "Live Machine Response", "id": "Respons Mesin Langsung"},
    "lab_compare_card": {"en": "Baseline vs Injected Spectrum", "id": "Spektrum Baseline vs Injeksi"},
    "lab_diff_table": {"en": "Signal Indicator Delta (Baseline vs Injected)", "id": "Delta Indikator Sinyal (Baseline vs Injeksi)"},
    "lab_sonify_card": {"en": "Vibration Sonification (Transformed Audio)", "id": "Sonifikasi Getaran (Audio Transformasi)"},
    "lab_sonify_disc": {"en": SONIFICATION_DISCLAIMER_EN, "id": SONIFICATION_DISCLAIMER_ID},
    "lab_btn_audio": {"en": "Generate Sonified Audio", "id": "Buat Audio Tersonifikasi"},
    "lab_asset_cmp": {"en": "Asset Comparison (Two Real Signals)", "id": "Perbandingan Aset (Dua Sinyal Nyata)"},
    "batch_screener": {"en": "Fleet Batch Screener", "id": "Pemindai Batch Armada"},
    "batch_btn_scan": {"en": "Scan fleet", "id": "Pindai armada"},
    "batch_btn_export": {"en": "Export CSV", "id": "Ekspor CSV"},
    "batch_btn_open": {"en": "Open Monitor", "id": "Buka Monitor"},
    "batch_oof_card": {"en": "5-Fold OOF Validation", "id": "Validasi 5-Fold OOF"},
    "batch_imp_card": {"en": "Top Physics Features (Gain %)", "id": "Fitur Fisika Teratas (Gain %)"},
    "batch_w_card": {"en": "Ensemble Offset Adjustment (W)", "id": "Penyesuaian Offset Ensemble (W)"},
    "batch_fail_card": {"en": "Model Failure Analysis · Verified 5-Fold OOF", "id": "Analisis Kegagalan Model · OOF 5-Fold Terverifikasi"},
    "status_nominal": {"en": "NOMINAL", "id": "NOMINAL"},
    "status_advisory": {"en": "ADVISORY", "id": "PERINGATAN"},
    "status_alert": {"en": "ALERT", "id": "SIAGA"},
    "prio_low": {"en": "Low", "id": "Rendah"},
    "prio_medium": {"en": "Medium", "id": "Sedang"},
    "prio_high": {"en": "High", "id": "Tinggi"},
    "err_empty": {"en": "Uploaded file is empty.", "id": "File yang diunggah kosong."},
    "err_limit": {"en": "File exceeds the 5 MB upload limit.", "id": "Ukuran file melebihi batas unggahan 5 MB."},
    "err_format": {"en": "Unsupported file format. Upload a .npy or .csv file.", "id": "Format file tidak didukung. Unggah file .npy atau .csv."},
}

FAULT_CUE_I18N: dict[str, dict[str, str]] = {
    "healthy": {
        "en": "Balanced shaft orders within load-adjusted baseline.",
        "id": "Order poros seimbang dalam baseline terkalibrasi beban.",
    },
    "imbalance": {
        "en": "Elevated 1X harmonic — consistent with possible mass unbalance.",
        "id": "Harmonik 1X meningkat — konsisten dengan dugaan ketidakseimbangan massa.",
    },
    "misalignment": {
        "en": "Elevated 2X/3X harmonics — consistent with shaft or coupling offset.",
        "id": "Harmonik 2X/3X meningkat — konsisten dengan dugaan ketidakselarasan poros/kopling.",
    },
    "bearing_fault": {
        "en": "Elevated envelope impulsiveness — consistent with bearing-related abnormality.",
        "id": "Impulsivitas envelope meningkat — konsisten dengan indikasi gangguan bearing.",
    },
    "looseness": {
        "en": "Broad harmonic energy with crest elevation — consistent with structural looseness.",
        "id": "Energi harmonik lebar & crest meningkat — konsisten dengan dugaan kelonggaran struktur.",
    },
}

FAULT_ACTION_I18N: dict[str, dict[str, str]] = {
    "healthy": {
        "en": "Continue routine vibration monitoring",
        "id": "Lanjutkan pemantauan getaran rutin",
    },
    "imbalance": {
        "en": "Verify rotor balance during scheduled inspection",
        "id": "Verifikasi keseimbangan rotor saat inspeksi terjadwal",
    },
    "misalignment": {
        "en": "Inspect coupling alignment; requires physical verification",
        "id": "Inspeksi kelurusan kopling; memerlukan verifikasi fisik",
    },
    "bearing_fault": {
        "en": "Inspect bearing assembly & lubrication; requires physical inspection",
        "id": "Inspeksi bearing & pelumasan; memerlukan pemeriksaan fisik",
    },
    "looseness": {
        "en": "Check baseplate & anchor bolt torque; requires physical inspection",
        "id": "Periksa torsi baut jangkar & baseplate; memerlukan pemeriksaan fisik",
    },
}


def t(key: str, lang: str = "en") -> str:
    entry = I18N.get(key)
    if not entry:
        return key
    return entry.get(lang, entry["en"])


def fault_cue(cls: str, lang: str = "en") -> str:
    entry = FAULT_CUE_I18N.get(cls)
    return entry.get(lang, entry["en"]) if entry else ""


def fault_action(cls: str, lang: str = "en") -> str:
    entry = FAULT_ACTION_I18N.get(cls)
    return entry.get(lang, entry["en"]) if entry else ""


# ---------------------------------------------------------------------------
# Vibration Sonification (explicitly transformed WAV audio)
# ---------------------------------------------------------------------------
def _loop_with_crossfade(sig: np.ndarray, repeats: int = 2, fade_samples: int = 48) -> np.ndarray:
    """Loop a 1D signal cleanly with short cosine crossfades to avoid click artifacts."""
    x = np.asarray(sig, dtype=np.float64).reshape(-1)
    if repeats <= 1 or len(x) <= 2 * fade_samples:
        return x.copy()
    parts = [x.copy()]
    w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples)))
    for _ in range(repeats - 1):
        prev = parts[-1]
        prev[-fade_samples:] = prev[-fade_samples:] * (1.0 - w) + x[:fade_samples] * w
        parts.append(x[fade_samples:].copy())
    return np.concatenate(parts)


def sonify_vibration(
    sig: np.ndarray,
    *,
    fs_orig: int = fd_core.FS,
    pitch_shift: float = 8.0,
    repeats: int = 2,
    ref_peak: float | None = None,
    target_peak: float = 0.90,
    min_duration_s: float = 2.0,
) -> dict[str, Any]:
    """Convert an actual 2,048-sample vibration signal into a standard audible 44.1 kHz PCM WAV.

    Transformation steps (explicitly transformed audio — NOT actual machine sound):
      1. Remove DC offset (zero-mean).
      2. Shift frequency upward by `pitch_shift` (e.g. 8× maps 20–30 Hz shaft orders to
         160–240 Hz so standard laptop/phone speakers reproduce them clearly).
      3. Loop smoothly with short cosine crossfades so the playable clip lasts at least
         `min_duration_s` seconds (avoids short sub-second blips at high pitch shifts).
      4. Resample to universal standard 44,100 Hz 16-bit mono PCM WAV via linear interpolation.
      5. Apply gentle 20 ms fade-in/out and normalize to `ref_peak` (shared loudness) or own peak.
    """
    x = np.asarray(sig, dtype=np.float64).reshape(-1)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Input vibration signal must be non-empty and finite.")

    x = x - x.mean()
    rms_in = float(np.sqrt(np.mean(x**2)))
    peak_in = float(np.max(np.abs(x)))

    pitch_shift = float(np.clip(pitch_shift, 1.0, 16.0))
    # One original 1.0 s window lasts (1 / pitch_shift) s after pitch shifting.
    # Multiply user `repeats` so the clip is always comfortably audible (~2+ s).
    one_cycle_s = len(x) / (fs_orig * pitch_shift)
    eff_repeats = max(int(repeats), int(np.ceil(min_duration_s / max(one_cycle_s, 1e-4))))
    eff_repeats = min(eff_repeats, 64)
    looped = _loop_with_crossfade(x, repeats=eff_repeats, fade_samples=min(48, len(x) // 8))

    # Resample directly to standard 44,100 Hz WAV rate with exact pitch_shift time compression
    # Effective virtual source rate = fs_orig * pitch_shift
    fs_eff = fs_orig * pitch_shift
    dur_raw = len(looped) / fs_eff
    n_out = max(1, int(round(dur_raw * AUDIO_FS_TARGET)))
    t_in = np.linspace(0.0, 1.0, num=len(looped), endpoint=False)
    t_out = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    y = np.interp(t_out, t_in, looped)

    # Apply 20 ms edge fade to eliminate start/end speaker clicks
    n_fade = min(int(0.02 * AUDIO_FS_TARGET), len(y) // 10)
    if n_fade > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade)))
        y[:n_fade] *= ramp
        y[-n_fade:] *= ramp[::-1]

    # Normalization: shared reference preserves relative loudness between Healthy vs Fault
    denom = float(ref_peak) if (ref_peak is not None and ref_peak > 1e-8) else max(float(np.max(np.abs(y))), 1e-8)
    y_norm = np.clip((y / denom) * target_peak, -1.0, 1.0)
    pcm16 = (y_norm * 32767.0).astype("<i2")
    rms_out_db = float(20.0 * np.log10(np.sqrt(np.mean(y_norm**2)) + 1e-9))

    # Measure dominant audible output frequency for transparency
    spec = np.abs(np.fft.rfft(y_norm))
    freqs = np.fft.rfftfreq(len(y_norm), d=1.0 / AUDIO_FS_TARGET)
    dom_hz = float(freqs[int(np.argmax(spec[1:])) + 1]) if len(spec) > 1 else 0.0

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_FS_TARGET)
        wf.writeframes(pcm16.tobytes())

    duration_s = float(len(pcm16) / AUDIO_FS_TARGET)
    return {
        "wav_bytes": buf.getvalue(),
        "sample_rate": AUDIO_FS_TARGET,
        "duration_s": duration_s,
        "repeats": int(eff_repeats),
        "pitch_shift": pitch_shift,
        "norm_mode": "shared" if ref_peak is not None else "individual",
        "peak_in": peak_in,
        "rms_in": rms_in,
        "rms_out_dbfs": rms_out_db,
        "dom_audible_hz": dom_hz,
        "method_label": f"DC-removed · {pitch_shift:.0f}× pitch shift · looped {eff_repeats}× ({duration_s:.1f} s) · 44.1 kHz WAV",
    }


def sonify_pair(
    base_sig: np.ndarray,
    fault_sig: np.ndarray,
    *,
    pitch_shift: float = 8.0,
    repeats: int = 2,
    shared_scale: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sonify a Healthy/Baseline vs Fault/Injected signal pair with optional shared loudness."""
    ref_peak: float | None = None
    if shared_scale:
        b0 = np.asarray(base_sig, dtype=np.float64) - np.mean(base_sig)
        f0 = np.asarray(fault_sig, dtype=np.float64) - np.mean(fault_sig)
        ref_peak = max(float(np.max(np.abs(b0))), float(np.max(np.abs(f0))), 1e-8)
    a_base = sonify_vibration(base_sig, pitch_shift=pitch_shift, repeats=repeats, ref_peak=ref_peak)
    a_fault = sonify_vibration(fault_sig, pitch_shift=pitch_shift, repeats=repeats, ref_peak=ref_peak)
    return a_base, a_fault


# ---------------------------------------------------------------------------
# Baseline vs Injected Difference View
# ---------------------------------------------------------------------------
def compute_signal_difference(base_diag: dict[str, Any], inj_diag: dict[str, Any]) -> dict[str, Any]:
    """Compute exact (Injected − Baseline) waveform, FFT, envelope diffs and indicator table."""
    diff_sig = np.asarray(inj_diag["sig"], dtype=np.float32) - np.asarray(base_diag["sig"], dtype=np.float32)
    diff_fft = np.asarray(inj_diag["fft_amp"], dtype=np.float32) - np.asarray(base_diag["fft_amp"], dtype=np.float32)
    diff_env = np.asarray(inj_diag["env_amp"], dtype=np.float32) - np.asarray(base_diag["env_amp"], dtype=np.float32)

    rows = [
        ("RMS (g)", float(base_diag["rms"]), float(inj_diag["rms"])),
        ("Peak (g)", float(base_diag["peak"]), float(inj_diag["peak"])),
        ("Crest Factor", float(base_diag["crest"]), float(inj_diag["crest"])),
        ("Kurtosis", float(base_diag["kurt"]), float(inj_diag["kurt"])),
        ("BP Kurtosis", float(base_diag["bp_kurt"]), float(inj_diag["bp_kurt"])),
        ("1X Amp (g)", float(base_diag["order_amps"][1]), float(inj_diag["order_amps"][1])),
        ("2X Amp (g)", float(base_diag["order_amps"][2]), float(inj_diag["order_amps"][2])),
        ("3X Amp (g)", float(base_diag["order_amps"][3]), float(inj_diag["order_amps"][3])),
    ]
    summary = pd.DataFrame(
        [{"Indicator": lbl, "Baseline": b, "Injected": i, "Delta": i - b} for lbl, b, i in rows]
    )
    return {
        "t": base_diag["t"],
        "freqs": base_diag["freqs"],
        "diff_sig": diff_sig,
        "diff_fft": diff_fft,
        "diff_env": diff_env,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Two-Asset Comparison
# ---------------------------------------------------------------------------
def compare_two_assets(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two scored assets using identical preprocessing & report metadata differences."""
    ma, mb = res_a["meta"], res_b["meta"]
    da, db = res_a["diag"], res_b["diag"]
    pa, pb = res_a["pred"], res_b["pred"]

    cls_a, cls_b = str(pa["pred_label"][0]), str(pb["pred_label"][0])
    conf_a = float(pa["p_ens"][0, int(pa["pred_idx"][0])])
    conf_b = float(pb["p_ens"][0, int(pb["pred_idx"][0])])

    o1a = max(float(da["order_amps"][1]), 1e-6)
    o1b = max(float(db["order_amps"][1]), 1e-6)

    def _row(label: str, va: Any, vb: Any, delta: str = "—") -> dict[str, Any]:
        return {"Metric": label, "Asset A": str(va), "Asset B": str(vb), "Delta (B−A)": delta}

    rows = [
        _row("Asset ID", ma["id"], mb["id"]),
        _row("Predicted Class", fd_core.CLASS_DISPLAY[cls_a], fd_core.CLASS_DISPLAY[cls_b]),
        _row("Model Confidence", f"{conf_a * 100:.1f}%", f"{conf_b * 100:.1f}%", f"{(conf_b - conf_a) * 100:+.1f} pp"),
        _row("Machine Type", ma["machine_type"], mb["machine_type"]),
        _row("Bearing Model", ma["bearing_model"], mb["bearing_model"]),
        _row("Sensor Mount", ma["sensor_mount"], mb["sensor_mount"]),
        _row("RPM", f"{float(ma['rpm']):.0f}", f"{float(mb['rpm']):.0f}", f"{float(mb['rpm']) - float(ma['rpm']):+.0f}"),
        _row("Load %", f"{float(ma['load_pct']):.0f}%", f"{float(mb['load_pct']):.0f}%", f"{float(mb['load_pct']) - float(ma['load_pct']):+.0f} pp"),
        _row("Temp °C", f"{float(ma['temperature_c']):.1f}", f"{float(mb['temperature_c']):.1f}", f"{float(mb['temperature_c']) - float(ma['temperature_c']):+.1f}"),
        _row("RMS (g)", f"{da['rms']:.3f}", f"{db['rms']:.3f}", f"{db['rms'] - da['rms']:+.3f}"),
        _row("Crest Factor", f"{da['crest']:.2f}", f"{db['crest']:.2f}", f"{db['crest'] - da['crest']:+.2f}"),
        _row("Kurtosis", f"{da['kurt']:.2f}", f"{db['kurt']:.2f}", f"{db['kurt'] - da['kurt']:+.2f}"),
        _row("BP Kurtosis", f"{da['bp_kurt']:.2f}", f"{db['bp_kurt']:.2f}", f"{db['bp_kurt'] - da['bp_kurt']:+.2f}"),
        _row("1X Amp (g)", f"{da['order_amps'][1]:.3f}", f"{db['order_amps'][1]:.3f}", f"{db['order_amps'][1] - da['order_amps'][1]:+.3f}"),
        _row("2X / 1X", f"{da['order_amps'][2] / o1a:.2f}×", f"{db['order_amps'][2] / o1b:.2f}×", f"{db['order_amps'][2] / o1b - da['order_amps'][2] / o1a:+.2f}×"),
        _row("3X / 1X", f"{da['order_amps'][3] / o1a:.2f}×", f"{db['order_amps'][3] / o1b:.2f}×", f"{db['order_amps'][3] / o1b - da['order_amps'][3] / o1a:+.2f}×"),
        _row("BPFO Hz", f"{da['bpfo_hz']:.1f}", f"{db['bpfo_hz']:.1f}", f"{db['bpfo_hz'] - da['bpfo_hz']:+.1f}"),
        _row("BPFI Hz", f"{da['bpfi_hz']:.1f}", f"{db['bpfi_hz']:.1f}", f"{db['bpfi_hz'] - da['bpfi_hz']:+.1f}"),
    ]

    meta_diffs: list[str] = []
    if ma["machine_type"] != mb["machine_type"]:
        meta_diffs.append(f"Machine type ({ma['machine_type']} vs {mb['machine_type']})")
    if ma["bearing_model"] != mb["bearing_model"]:
        meta_diffs.append(f"Bearing ({ma['bearing_model']} vs {mb['bearing_model']})")
    if ma["sensor_mount"] != mb["sensor_mount"]:
        meta_diffs.append(f"Mount ({ma['sensor_mount']} vs {mb['sensor_mount']})")
    if abs(float(ma["rpm"]) - float(mb["rpm"])) > 50.0:
        meta_diffs.append(f"RPM ({float(ma['rpm']):.0f} vs {float(mb['rpm']):.0f})")
    if abs(float(ma["load_pct"]) - float(mb["load_pct"])) > 10.0:
        meta_diffs.append(f"Load ({float(ma['load_pct']):.0f}% vs {float(mb['load_pct']):.0f}%)")

    return {
        "table": pd.DataFrame(rows),
        "meta_diffs": meta_diffs,
        "cls_a": cls_a,
        "cls_b": cls_b,
        "conf_a": conf_a,
        "conf_b": conf_b,
    }
