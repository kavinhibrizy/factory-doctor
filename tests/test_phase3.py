"""Unit and integration tests for Factory Doctor Phase 3 features.

Run with:
    python tests/test_phase3.py
"""

from __future__ import annotations

import io
import py_compile
import sys
import warnings
import wave
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import fd_core  # noqa: E402
import fd_phase3  # noqa: E402

DATA_DIR = REPO / "data"
MODEL_DIR = REPO / "models"


def _wav_peak_and_rate(wav_bytes: bytes) -> tuple[int, int, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        rate = wf.getframerate()
        nframes = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(nframes), dtype="<i2")
        return rate, nframes, int(np.max(np.abs(pcm)))


def main() -> None:
    py_compile.compile(str(REPO / "fd_phase3.py"), doraise=True)
    py_compile.compile(str(REPO / "app.py"), doraise=True)
    print("[PASS] py_compile fd_phase3.py & app.py")

    bundle = fd_core.load_bundle(MODEL_DIR)
    train_df = pd.read_csv(DATA_DIR / "train_machines.csv")
    train_vib = np.load(DATA_DIR / "train_vibration.npy", mmap_mode="r")
    h_idx = int(train_df.index[train_df["label"] == "healthy"][0])
    b_idx = int(train_df.index[train_df["label"] == "bearing_fault"][0])
    h_sig = np.asarray(train_vib[h_idx], dtype=np.float32)
    h_meta = train_df.iloc[h_idx].to_dict()
    b_row = bundle["bearings"][bundle["bearings"]["bearing_model"] == str(h_meta["bearing_model"])].iloc[0].to_dict()

    # 1. Vibration sonification (standard 44.1 kHz audible WAV + shared loudness preserves delta)
    inj_sig = fd_core.apply_fault_injection(h_sig, rpm=float(h_meta["rpm"]), bearing_row=b_row, amp_1x=1.2)
    aud_single = fd_phase3.sonify_vibration(h_sig, pitch_shift=8.0, repeats=2)
    rate, nframes, peak = _wav_peak_and_rate(aud_single["wav_bytes"])
    assert rate == 44100, rate
    assert aud_single["duration_s"] >= 1.8 and peak > 1000, (aud_single["duration_s"], peak)
    assert aud_single["dom_audible_hz"] >= 120.0, aud_single["dom_audible_hz"]
    assert "44.1 kHz WAV" in aud_single["method_label"]

    p_base, p_inj = fd_phase3.sonify_pair(h_sig, inj_sig, pitch_shift=8.0, repeats=2, shared_scale=True)
    _, _, pk_b = _wav_peak_and_rate(p_base["wav_bytes"])
    _, _, pk_i = _wav_peak_and_rate(p_inj["wav_bytes"])
    assert pk_i > pk_b, f"Expected injected peak ({pk_i}) > baseline peak ({pk_b}) under shared scale"

    p_base_ind, p_inj_ind = fd_phase3.sonify_pair(h_sig, inj_sig, pitch_shift=8.0, repeats=2, shared_scale=False)
    _, _, pk_bi = _wav_peak_and_rate(p_base_ind["wav_bytes"])
    _, _, pk_ii = _wav_peak_and_rate(p_inj_ind["wav_bytes"])
    assert abs(pk_bi - pk_ii) < 200, (pk_bi, pk_ii)

    try:
        fd_phase3.sonify_vibration(np.array([0.0, np.nan, 0.1]))
        raise AssertionError("Expected ValueError on NaN signal")
    except ValueError:
        pass
    print(f"[PASS] sonify_vibration & sonify_pair (shared pk_b={pk_b} < pk_i={pk_i})")

    # 2. Baseline vs Injected difference calculations
    d_base = fd_core.compute_signal_diagnostics(h_sig, float(h_meta["rpm"]), b_row)
    d_inj = fd_core.compute_signal_diagnostics(inj_sig, float(h_meta["rpm"]), b_row)
    diff_zero = fd_phase3.compute_signal_difference(d_base, d_base)
    assert np.allclose(diff_zero["diff_sig"], 0.0)
    assert np.allclose(diff_zero["diff_fft"], 0.0)
    assert np.allclose(diff_zero["summary"]["Delta"].values, 0.0)

    diff = fd_phase3.compute_signal_difference(d_base, d_inj)
    assert len(diff["summary"]) == 8
    for _, r in diff["summary"].iterrows():
        assert abs((r["Injected"] - r["Baseline"]) - r["Delta"]) < 1e-6
    rms_delta = float(diff["summary"].loc[diff["summary"]["Indicator"] == "RMS (g)", "Delta"].values[0])
    o1_delta = float(diff["summary"].loc[diff["summary"]["Indicator"] == "1X Amp (g)", "Delta"].values[0])
    assert rms_delta > 0.3 and o1_delta > 0.5, (rms_delta, o1_delta)
    print(f"[PASS] compute_signal_difference (dRMS=+{rms_delta:.3f} g, d1X=+{o1_delta:.3f} g)")

    # 3. Two-asset comparison
    b_sig = np.asarray(train_vib[b_idx], dtype=np.float32)
    b_meta = train_df.iloc[b_idx].to_dict()
    b_brow = bundle["bearings"][bundle["bearings"]["bearing_model"] == str(b_meta["bearing_model"])].iloc[0].to_dict()
    res_a = {"meta": h_meta, "pred": fd_core.predict_single_signal(h_sig, h_meta, bundle), "diag": d_base}
    res_b = {"meta": b_meta, "pred": fd_core.predict_single_signal(b_sig, b_meta, bundle), "diag": fd_core.compute_signal_diagnostics(b_sig, float(b_meta["rpm"]), b_brow)}
    cmp_out = fd_phase3.compare_two_assets(res_a, res_b)
    assert len(cmp_out["table"]) == 18
    cmp_same = fd_phase3.compare_two_assets(res_a, res_a)
    assert cmp_same["meta_diffs"] == []
    print(f"[PASS] compare_two_assets (18 rows, {len(cmp_out['meta_diffs'])} metadata diff flags)")

    # 4. Bilingual dictionary completeness
    for key, entry in fd_phase3.I18N.items():
        assert entry.get("en", "").strip(), f"Empty EN for {key}"
        assert entry.get("id", "").strip(), f"Empty ID for {key}"
    for cls in fd_core.CLASSES:
        assert fd_phase3.fault_cue(cls, "en") and fd_phase3.fault_cue(cls, "id")
        assert fd_phase3.fault_action(cls, "en") and fd_phase3.fault_action(cls, "id")
    print(f"[PASS] Bilingual I18N dictionary ({len(fd_phase3.I18N)} keys × EN/ID)")

    # 5. AppTest interactive verification (all 3 pages, EN <-> ID, Lab modes, sonification, asset comparison)
    from streamlit.testing.v1 import AppTest

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=60).run()
        assert not at.exception, f"Initial load exception: {at.exception}"

        # Switch language to ID and verify translated nav & subtitle
        lang_ctrl = [s for s in at.segmented_control if s.key == "ui_lang"][0]
        lang_ctrl.set_value("id").run()
        assert not at.exception, f"ID toggle exception: {at.exception}"
        all_labels = [b.label for b in at.button]
        assert "Monitor Mesin" in all_labels and "Lab Injeksi Fault" in all_labels, all_labels
        assert "Sinyal Getaran Tersonifikasi" in "\n".join(m.value for m in at.markdown)

        # Go to Fault Injection Lab in ID mode
        [b for b in at.button if b.key == "nav_lab"][0].click().run()
        assert not at.exception, f"Lab nav exception: {at.exception}"
        for mode in ("Side-by-Side", "Difference", "Overlay"):
            [s for s in at.segmented_control if s.key == "lab_cmp_mode"][0].set_value(mode).run()
            assert not at.exception, f"Lab display mode {mode} exception: {at.exception}"

        # Test scenarios & Asset Comparison presets
        [b for b in at.button if b.key == "lab_sc_Bearing"][0].click().run()
        assert not at.exception
        [s for s in at.selectbox if s.key == "cmp_preset"][0].select("Housing vs Base").run()
        assert not at.exception
        [s for s in at.selectbox if s.key == "cmp_preset"][0].select("Custom").run()
        assert not at.exception

        # Switch back to EN & check Batch view
        [s for s in at.segmented_control if s.key == "ui_lang"][0].set_value("en").run()
        assert not at.exception
        [b for b in at.button if b.key == "nav_batch"][0].click().run()
        assert not at.exception

        st_warns = [w for w in caught if any(k in str(w.message).lower() for k in ("streamlit", "deprecat", "session state"))]
        assert len(st_warns) == 0, f"Unexpected Streamlit warnings: {[str(w.message) for w in st_warns]}"
    print("[PASS] AppTest Phase 3 (EN<->ID, Lab modes, Sonification, Asset Comparison, 0 errors, 0 warnings)")


if __name__ == "__main__":
    main()
