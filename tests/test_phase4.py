"""Unit, security, artifact, and clean-environment tests for Factory Doctor Phase 4.

Run with:
    python tests/test_phase4.py
"""

from __future__ import annotations

import importlib.metadata
import io
import py_compile
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import fd_core  # noqa: E402
import fd_inference  # noqa: E402

DATA_DIR = REPO / "data"
MODEL_DIR = REPO / "models"
CACHE_DIR = REPO / "experiments" / "cache"


def main() -> None:
    # 1. Syntax check across all runtime modules
    for fname in ("fd_core.py", "fd_inference.py", "fd_phase2.py", "fd_phase3.py", "app.py"):
        py_compile.compile(str(REPO / fname), doraise=True)
    print("[PASS] py_compile all 5 runtime modules")

    # 2. Pure Python (no Streamlit import) & cwd-independent relative paths in subprocess
    with tempfile.TemporaryDirectory() as tmp:
        code = (
            f"import sys; sys.path.insert(0, {str(REPO)!r}); "
            "import fd_inference; "
            "assert 'streamlit' not in sys.modules, 'fd_inference must not import streamlit'; "
            "r = fd_inference.verify_model_artifacts(); "
            "assert r['ok'], r['issues']; "
            "assert not r['warnings'], r['warnings']; "
            "print('clean_cwd_ok', r['model_version'])"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=tmp, capture_output=True, text=True, check=True)
        assert "clean_cwd_ok" in proc.stdout, proc.stdout + proc.stderr
    print("[PASS] Streamlit-free fd_inference & cwd-independent artifact verification")

    # 3. Artifact checker catches LFS pointers, missing files, and CRLF warnings
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "models").mkdir()
        (td / "data").mkdir()
        (td / "models" / "lgb_v5.txt").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:00\n")
        (td / "models" / "xgb_v5.json").write_bytes(b"{}")
        # bundle_meta.joblib intentionally missing
        bad = fd_inference.verify_model_artifacts(td / "models", td / "data")
        assert not bad["ok"]
        joined = " ".join(bad["issues"])
        assert "LFS pointer" in joined and "bundle_meta.joblib" in joined and "bearings.csv" in joined, bad["issues"]

        (td / "models" / "lgb_v5.txt").write_bytes(b"tree\r\nversion=v4\r\n")
        (td / "models" / "bundle_meta.joblib").write_bytes(b"ok")
        (td / "data" / "bearings.csv").write_bytes(b"bearing_model\n")
        warn_res = fd_inference.verify_model_artifacts(td / "models", td / "data")
        assert warn_res["ok"] and any("CRLF" in w for w in warn_res["warnings"]), warn_res
    print("[PASS] verify_model_artifacts detects LFS pointers, missing files & CRLF")

    # 4. Pinned requirements.txt matches installed environment
    req_lines = [
        ln.strip()
        for ln in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    for ln in req_lines:
        assert "==" in ln, f"Unpinned dependency: {ln}"
        pkg, ver = ln.split("==", 1)
        inst = importlib.metadata.version(pkg.strip())
        assert inst == ver.strip(), f"Pin mismatch for {pkg}: req={ver}, installed={inst}"
    print(f"[PASS] requirements.txt pinned & verified ({len(req_lines)}/{len(req_lines)} exact matches)")

    # 5. Unified predict_machine: determinism, probability sum, cached vs raw parity
    bundle = fd_core.load_bundle(MODEL_DIR)
    train_df = pd.read_csv(DATA_DIR / "train_machines.csv")
    train_vib = np.load(DATA_DIR / "train_vibration.npy", mmap_mode="r")
    F_tr = pd.read_pickle(CACHE_DIR / "F_train.pkl").astype(np.float32)

    meta0 = train_df.iloc[0].to_dict()
    sig0 = np.asarray(train_vib[0], dtype=np.float32)
    out_raw = fd_inference.predict_machine(sig0, meta0, bundle, use_offsets=True)
    out_rep = fd_inference.predict_machine(sig0, meta0, bundle, use_offsets=True)
    out_cached = fd_inference.predict_machine(sig0, meta0, bundle, use_offsets=True, F_row=F_tr.iloc[[0]])
    assert out_raw["predicted_class"] == out_rep["predicted_class"] == out_cached["predicted_class"]
    for out in (out_raw, out_cached):
        for pk in ("p_lgb", "p_xgb", "p_ens"):
            pv = np.asarray(out["probabilities"][pk], dtype=np.float64)
            assert np.isfinite(pv).all() and (pv >= 0).all() and (pv <= 1).all()
            assert abs(float(pv.sum()) - 1.0) < 1e-4, (pk, pv.sum())
    assert np.allclose(out_raw["probabilities"]["p_ens"], out_cached["probabilities"]["p_ens"], atol=1e-4)
    print(f"[PASS] predict_machine determinism, probability sum & live/cache parity ({out_raw['predicted_class']})")

    # 6. Chunked batch scoring preserves order, progress callbacks & probability validity
    sub_meta = train_df.iloc[:7].reset_index(drop=True)
    sub_vib = np.asarray(train_vib[:7], dtype=np.float32)
    sub_F = F_tr.iloc[:7].reset_index(drop=True)
    ticks: list[tuple[int, int]] = []
    b_cached = fd_inference.score_batch_chunked(
        None, sub_meta, bundle, F_cache=sub_F, chunk_size=3, progress_cb=lambda d, n: ticks.append((d, n))
    )
    b_raw = fd_inference.score_batch_chunked(
        sub_vib, sub_meta, bundle, F_cache=None, chunk_size=3
    )
    assert ticks == [(3, 7), (6, 7), (7, 7)], ticks
    assert b_cached["pred_label"] == b_raw["pred_label"]
    assert np.allclose(b_cached["p_ens"].sum(axis=1), 1.0, atol=1e-4)
    assert np.allclose(b_cached["p_ens"], b_raw["p_ens"], atol=1e-4)
    assert len(b_cached["health_features"]) == 7
    print("[PASS] score_batch_chunked (cached & live raw extraction, order, callbacks, prob sum)")

    # 7. Strict CSV/NPY validation (12 cases)
    tpl = fd_inference.build_input_templates(sig0, meta0)
    assert fd_inference.validate_and_parse_signals(tpl["vib_csv"], "t.csv")[0].shape == (1, 2048)
    assert fd_inference.validate_and_parse_signals(b"accel_g\n" + tpl["vib_csv"], "h.csv")[0].shape == (1, 2048)
    assert fd_inference.validate_and_parse_signals(tpl["vib_npy"], "t.npy")[0].shape == (1, 2048)
    assert fd_inference.validate_and_parse_signals(b"", "e.csv")[0] is None
    assert fd_inference.validate_and_parse_signals(b"1,2,3", "bad.txt")[0] is None
    assert fd_inference.validate_and_parse_signals(b"0\n" * 1024, "short.csv")[0] is None
    assert fd_inference.validate_and_parse_signals(b"0\n" * (3 * 1024 * 1024), "big.csv")[0] is None
    nan_buf = io.BytesIO()
    bad_sig = sig0.copy()
    bad_sig[0] = np.nan
    np.save(nan_buf, bad_sig, allow_pickle=False)
    assert "non-finite" in fd_inference.validate_and_parse_signals(nan_buf.getvalue(), "nan.npy")[1]
    obj_buf = io.BytesIO()
    np.save(obj_buf, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    assert "Pickled" in fd_inference.validate_and_parse_signals(obj_buf.getvalue(), "obj.npy")[1]
    print("[PASS] validate_and_parse_signals security & schema checks")

    # 8. AppTest full smoke test across all 3 pages
    from streamlit.testing.v1 import AppTest

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=60).run()
        assert not at.exception, f"Monitor exception: {at.exception}"
        [b for b in at.button if b.key == "nav_lab"][0].click().run()
        assert not at.exception, f"Lab exception: {at.exception}"
        [b for b in at.button if b.key == "nav_batch"][0].click().run()
        assert not at.exception, f"Batch exception: {at.exception}"
        [b for b in at.button if b.key == "btn_scan_fleet"][0].click().run()
        assert not at.exception, f"Scan exception: {at.exception}"
        st_warns = [w for w in caught if any(k in str(w.message).lower() for k in ("streamlit", "deprecat", "session state"))]
        assert not st_warns, [str(w.message) for w in st_warns]
    print("[PASS] AppTest full 3-page startup & chunked batch scan (0 errors, 0 warnings)")


if __name__ == "__main__":
    main()
