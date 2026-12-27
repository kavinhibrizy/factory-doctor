"""Fresh-clone / Cloud Upload Mode tests (no competition datasets or OOF cache).

Simulates Streamlit Community Cloud where only tracked files exist:
  - models/lgb_v5.txt, models/xgb_v5.json, models/bundle_meta.joblib
  - data/bearings.csv
  - (NO train_vibration.npy, test_vibration.npy, *_machines.csv, F_*.pkl, oof_v5_predictions.npz)

Run with:
    python tests/test_cloud_mode.py
"""

from __future__ import annotations

import py_compile
import shutil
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


def main() -> None:
    py_compile.compile(str(REPO / "fd_inference.py"), doraise=True)
    py_compile.compile(str(REPO / "app.py"), doraise=True)
    print("[PASS] py_compile fd_inference.py & app.py")

    # 1. Synthetic demo signal unit check
    s1, m1 = fd_inference.build_synthetic_demo_signal()
    s2, m2 = fd_inference.build_synthetic_demo_signal()
    assert s1.shape == (fd_core.FS,) and s1.dtype == np.float32
    assert np.isfinite(s1).all()
    assert np.array_equal(s1, s2), "Synthetic demo signal must be deterministic"
    assert m1["is_synthetic"] is True and m1["id"] == "SYNTH-DEMO-01"
    print("[PASS] build_synthetic_demo_signal deterministic & explicitly flagged is_synthetic=True")

    # 2. Inference & chunked batch scoring with zero dataset files
    bundle = fd_core.load_bundle(REPO / "models")
    out = fd_inference.predict_machine(s1, m1, bundle, use_offsets=True)
    p_ens = out["probabilities"]["p_ens"]
    assert np.isfinite(p_ens).all() and abs(float(p_ens.sum()) - 1.0) < 1e-4

    batch_sig = np.stack([s1, s1 * 1.3, s1 * 0.8, s1 * 1.1])
    batch_meta = pd.DataFrame([{**m1, "id": f"SYNTH-{i}"} for i in range(4)])
    b_res = fd_inference.score_batch_chunked(batch_sig, batch_meta, bundle, F_cache=None, chunk_size=2)
    assert len(b_res["pred_label"]) == 4
    assert np.allclose(b_res["p_ens"].sum(axis=1), 1.0, atol=1e-4)
    print(f"[PASS] Cloud single & chunked batch inference ({out['predicted_class']}, 4 rows)")

    # 3. Full AppTest inside a simulated fresh-clone directory (no competition data or OOF cache)
    from streamlit.testing.v1 import AppTest

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "data").mkdir()
        (td / "models").mkdir()
        (td / "experiments" / "cache").mkdir(parents=True)

        # Copy ONLY tracked runtime files
        for fname in ("app.py", "fd_core.py", "fd_data_provider.py", "fd_inference.py", "fd_phase2.py", "fd_phase3.py", "data_manifest.json"):
            shutil.copy2(REPO / fname, td / fname)
        shutil.copy2(REPO / "data" / "bearings.csv", td / "data" / "bearings.csv")
        for mf in ("lgb_v5.txt", "xgb_v5.json", "bundle_meta.joblib"):
            shutil.copy2(REPO / "models" / mf, td / "models" / mf)

        # Note: add isolated copy dir to front of sys.path in test runner subprocess
        # so AppTest strictly imports the isolated copy with empty data/ & cache/.
        import subprocess

        driver_code = f"""
import sys, warnings
sys.path.insert(0, {str(td)!r})
from streamlit.testing.v1 import AppTest

warnings.simplefilter("always")
with warnings.catch_warnings(record=True) as wrec:
    at = AppTest.from_file({str(td / 'app.py')!r}, default_timeout=60).run()
    assert not at.exception, f"Cloud Monitor exception: {{at.exception}}"
    md1 = "\\n".join(m.value for m in at.markdown)
    assert "CLOUD UPLOAD MODE" in md1
    assert "SYNTH-DEMO-01" in md1
    assert ">SYNTHETIC DEMO<" in md1
    assert ">TEST<" not in md1
    assert "DATASET REQUIRED" in md1
    # Test Explain This Diagnosis in Cloud Mode
    [b for b in at.button if b.key == "btn_explain_diag"][0].click().run()
    assert not at.exception, f"Cloud TreeSHAP exception: {{at.exception}}"
    assert "LightGBM Native TreeSHAP" in "\\n".join(m.value for m in at.markdown)
    # Test EN -> ID toggle in Cloud Mode
    [s for s in at.segmented_control if s.key == "ui_lang"][0].set_value("id").run()
    assert "MODE CLOUD UPLOAD" in "\\n".join(m.value for m in at.markdown)
    assert "Monitor Mesin" in [b.label for b in at.button]
    [s for s in at.segmented_control if s.key == "ui_lang"][0].set_value("en").run()
    # Test Fault Injection Lab in Cloud Mode
    [b for b in at.button if b.key == "nav_lab"][0].click().run()
    assert not at.exception, f"Cloud Lab exception: {{at.exception}}"
    [b for b in at.button if b.key == "lab_sc_1X"][0].click().run()
    assert not at.exception, f"Cloud Lab 1X exception: {{at.exception}}"
    [s for s in at.segmented_control if s.key == "lab_cmp_mode"][0].set_value("Difference").run()
    assert not at.exception
    [s for s in at.selectbox if s.key == "ui_lab_src"][0].select("Upload .npy / .csv").run()
    assert not at.exception
    # Test Batch & Model Health in Cloud Mode
    [b for b in at.button if b.key == "nav_batch"][0].click().run()
    assert not at.exception, f"Cloud Batch exception: {{at.exception}}"
    md3 = "\\n".join(m.value for m in at.markdown)
    assert "5-Fold OOF Validation" in md3
    assert "Ensemble Offset Adjustment (W)" in md3
    assert "OOF CACHE MISSING" in md3
    assert "Top Physics Features (Gain %)" in md3
    assert "{{html.escape" not in md3
    st_w = [w for w in wrec if any(k in str(w.message).lower() for k in ("streamlit", "deprecat", "session state"))]
    assert not st_w, [str(w.message) for w in st_w]
print("CLOUD_APPTEST_OK")
"""
        driver_file = td / "_run_cloud_test.py"
        driver_file.write_text(driver_code, encoding="utf-8")
        proc = subprocess.run([sys.executable, str(driver_file)], cwd=str(td), capture_output=True, text=True)
        if proc.returncode != 0 or "CLOUD_APPTEST_OK" not in proc.stdout:
            raise AssertionError(f"Cloud AppTest failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    print("[PASS] Fresh-clone Cloud Upload Mode AppTest (all 3 views, TreeSHAP, EN/ID, Lab, OOF, 0 errors, 0 warnings)")


if __name__ == "__main__":
    main()
