"""Unit and integration tests for Factory Doctor Phase 2 calculations.

Run with:
    python tests/test_phase2.py
"""

from __future__ import annotations

import py_compile
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import fd_core  # noqa: E402
import fd_phase2  # noqa: E402

DATA_DIR = REPO / "data"
MODEL_DIR = REPO / "models"
CACHE_DIR = REPO / "experiments" / "cache"
OOF_PATH = CACHE_DIR / "oof_v5_predictions.npz"


def main() -> None:
    # 0. Syntax checks
    py_compile.compile(str(REPO / "fd_phase2.py"), doraise=True)
    py_compile.compile(str(REPO / "app.py"), doraise=True)
    print("[PASS] py_compile fd_phase2.py & app.py")

    bundle = fd_core.load_bundle(MODEL_DIR)
    train_df = pd.read_csv(DATA_DIR / "train_machines.csv")
    F_tr = pd.read_pickle(CACHE_DIR / "F_train.pkl").astype(np.float32)
    classes = list(bundle["classes"])

    # 1. Feature family mapping
    assert fd_phase2.feature_family("excess_x1a") == "Healthy Ridge Excess"
    assert fd_phase2.feature_family("e450_env_bpfo_score") == "Envelope & Bearing"
    assert fd_phase2.feature_family("ls1.0_log") == "Orders & Harmonics"
    assert fd_phase2.feature_family("crest") == "Time / Spectral / Other"
    print("[PASS] feature_family categorization")

    # 2. Healthy empirical reference quantiles
    h_ref = fd_phase2.compute_healthy_reference(F_tr, train_df, bundle["ridges"])
    assert h_ref["n_healthy"] == int((train_df["label"] == "healthy").sum())
    for k, q in h_ref["quantiles"].items():
        assert q["p50"] <= q["p90"] <= q["p95"] <= q["p99"] <= q["p995"], (k, q)
    print(f"[PASS] compute_healthy_reference (n_healthy={h_ref['n_healthy']:,})")

    # Pick one real healthy row and one real bearing_fault row
    idx_h = int(train_df.index[train_df["label"] == "healthy"][0])
    idx_b = int(train_df.index[train_df["label"] == "bearing_fault"][0])
    F_h = F_tr.iloc[[idx_h]].reset_index(drop=True)
    F_b = F_tr.iloc[[idx_b]].reset_index(drop=True)
    G_h = fd_core.apply_healthy_ridges(F_h, bundle["ridges"])
    G_b = fd_core.apply_healthy_ridges(F_b, bundle["ridges"])
    pred_h = fd_core.predict_from_642(G_h, bundle, use_offsets=True)
    pred_b = fd_core.predict_from_642(G_b, bundle, use_offsets=True)

    # 3. Machine Health Index
    hi_h = fd_phase2.compute_health_index(pred_h["p_ens"][0], classes, G_h.iloc[0], h_ref)
    hi_b = fd_phase2.compute_health_index(pred_b["p_ens"][0], classes, G_b.iloc[0], h_ref)
    for hi in (hi_h, hi_b):
        assert 0.0 <= hi["score"] <= 100.0
        assert len(hi["indicators"]) == 4
        expected = round(100.0 - float(np.clip(hi["fault_penalty"] + hi["signal_penalty"] + hi["excess_penalty"], 0.0, 100.0)), 1)
        assert abs(hi["score"] - expected) < 1e-6, (hi["score"], expected)
        assert "Not a validated RUL estimate" in hi["disclaimer"]
    assert hi_h["score"] > hi_b["score"], (hi_h["score"], hi_b["score"])
    print(f"[PASS] compute_health_index (healthy={hi_h['score']:.1f}, bearing={hi_b['score']:.1f})")

    # 4. Maintenance Priority (default & custom thresholds)
    pr_h = fd_phase2.compute_maintenance_priority(hi_h, pred_h["p_ens"][0], classes)
    pr_b = fd_phase2.compute_maintenance_priority(hi_b, pred_b["p_ens"][0], classes)
    assert pr_h["priority"] in ("Low", "Medium", "High") and pr_h["reasons"]
    assert pr_b["priority"] == "High" and pr_b["reasons"]
    pr_strict = fd_phase2.compute_maintenance_priority(hi_h, pred_h["p_ens"][0], classes, med_cutoff=101.0)
    assert pr_strict["priority"] in ("Medium", "High")
    print(f"[PASS] compute_maintenance_priority (healthy={pr_h['priority']}, bearing={pr_b['priority']})")

    # 5. Native exact TreeSHAP explainability
    exp = fd_phase2.explain_single_prediction(G_b, bundle, target_class="bearing_fault", top_k=8)
    for m_key in ("lgb", "xgb"):
        info = exp[m_key]
        assert info["additivity_error"] < 1e-3, (m_key, info["additivity_error"])
        top_df = info["top"]
        assert len(top_df) == 8
        for _, r in top_df.iterrows():
            fn = r["feature"]
            assert abs(float(r["value"]) - float(G_b[fn].values[0])) < 1e-4, fn
    print(
        f"[PASS] explain_single_prediction TreeSHAP additivity "
        f"(lgb_err={exp['lgb']['additivity_error']:.2e}, xgb_err={exp['xgb']['additivity_error']:.2e})"
    )

    # 6. Ridge excess baseline breakdown matches fd_core.apply_healthy_ridges exactly
    ex_df = fd_phase2.compute_excess_breakdown(F_b, bundle["ridges"])
    assert len(ex_df) == 8
    for _, r in ex_df.iterrows():
        assert abs((r["observed"] - r["expected_healthy"]) - r["excess"]) < 1e-5
        assert abs(r["excess"] - float(G_b[r["feature"]].values[0])) < 1e-5, r["feature"]
    print("[PASS] compute_excess_breakdown parity with fd_core (8/8 features)")

    # 7. W offset decomposition matches fd_core.predict_from_642 exactly
    wo = fd_phase2.compute_w_offset_analysis(pred_b["p_lgb"][0], pred_b["p_xgb"][0], bundle)
    pred_b_raw = fd_core.predict_from_642(G_b, bundle, use_offsets=False)
    assert wo["pred_raw"] == pred_b_raw["pred_label"][0]
    assert wo["pred_off"] == pred_b["pred_label"][0]
    wdf = wo["table"]
    assert np.allclose(wdf["log_p_ens"].values + wdf["w_offset"].values, wdf["adjusted_score"].values, atol=1e-9)
    print(f"[PASS] compute_w_offset_analysis exact match (raw={wo['pred_raw']}, +W={wo['pred_off']})")

    # 8. Verified 5-fold OOF Failure Analysis
    assert OOF_PATH.exists(), f"Missing verified OOF cache: {OOF_PATH}"
    with np.load(OOF_PATH, allow_pickle=False) as z:
        oof_data = {k: z[k] for k in z.files}
    rep = fd_phase2.compute_oof_failure_analysis(oof_data, train_df, F_tr, bundle["ridges"])
    assert rep["n_total"] == len(train_df) == 20000
    assert rep["audit"]["duplicate_ids"] == 0
    assert rep["audit"]["ridge_fit_in_fold"] is True
    assert len(rep["by_mount"]) == 2
    assert len(rep["by_mtype"]) == 4
    assert len(rep["by_bearing"]) == 6
    imb = rep["imbalance"]
    brg = rep["bearing"]
    assert imb["to_healthy_off"] >= 0 and brg["mb_to_healthy_off"] >= 0
    print(
        f"[PASS] compute_oof_failure_analysis (errors raw={rep['n_errors_raw']}, +W={rep['n_errors_off']} | "
        f"Imb->H={imb['to_healthy_off']} | Brg->H={brg['to_healthy_off']}, MB={brg['mb_to_healthy_off']})"
    )

    # 9. AppTest smoke test across all 3 pages + Phase 2 interactive controls
    from streamlit.testing.v1 import AppTest

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at = AppTest.from_file(str(REPO / "app.py"), default_timeout=60).run()
        assert not at.exception, f"Initial load exception: {at.exception}"
        md_mon = "\n".join(m.value for m in at.markdown)
        assert "Machine Health Index" in md_mon
        assert "Maintenance Priority" in md_mon
        assert "Not a validated RUL estimate" in md_mon

        # Click Explain This Diagnosis
        [b for b in at.button if b.key == "btn_explain_diag"][0].click().run()
        assert not at.exception, f"Explain exception: {at.exception}"
        md_exp = "\n".join(m.value for m in at.markdown)
        assert "Diagnostic Explanation" in md_exp
        assert "LightGBM Native TreeSHAP" in md_exp
        assert "XGBoost Native TreeSHAP" in md_exp

        # Switch to Batch & Model Health
        [b for b in at.button if b.key == "nav_batch"][0].click().run()
        assert not at.exception, f"Batch nav exception: {at.exception}"
        md_batch = "\n".join(m.value for m in at.markdown)
        assert "Ensemble Offset Adjustment (W)" in md_batch
        assert "Model Failure Analysis" in md_batch
        assert "Investigation 1" in md_batch
        assert "Investigation 2" in md_batch

        st_warns = [w for w in caught if any(k in str(w.message).lower() for k in ("streamlit", "deprecat", "session state"))]
        assert len(st_warns) == 0, f"Unexpected Streamlit warnings: {[str(w.message) for w in st_warns]}"
    print("[PASS] AppTest Phase 2 UI (0 exceptions, 0 Streamlit warnings)")


if __name__ == "__main__":
    main()
