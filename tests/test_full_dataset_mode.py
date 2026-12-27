"""Tests for Full Dataset Mode provisioning, integrity, and parity."""

from __future__ import annotations

import hashlib
import json
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fd_core
import fd_data_provider
import fd_inference
import fd_phase2
import fd_phase3


def _check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))
    if not ok:
        raise AssertionError(f"{name}: {detail}")


def test_manifest_and_hashes() -> None:
    manifest = fd_data_provider.load_manifest(ROOT / "data_manifest.json")
    _check("manifest_schema", "assets" in manifest and len(manifest["assets"]) == 8, str(len(manifest.get("assets", {}))))
    for key, entry in manifest["assets"].items():
        p = ROOT / entry["relative_path"]
        ok, err = fd_data_provider.verify_local_asset(p, entry["sha256"], entry["size_bytes"])
        _check(f"local_hash_{key}", ok, err or f"{entry['size_bytes']} bytes verified")


def test_download_verification_and_fallback() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "source.bin"
        payload = b"factory-doctor-verified-payload-12345"
        src.write_bytes(payload)
        good_sha = hashlib.sha256(payload).hexdigest()
        bad_sha = "0" * 64

        # Default production mode must reject file://, http://, untrusted hosts, and .part targets
        dst_reject = tmp_path / "out_reject" / "source.bin"
        ok_file_def, _ = fd_data_provider.download_and_verify_asset(
            src.as_uri(), dst_reject, expected_sha256=good_sha, expected_size=len(payload)
        )
        _check("download_rejects_file_scheme_by_default", not ok_file_def)

        ok_http, _ = fd_data_provider.download_and_verify_asset(
            "http://huggingface.co/datasets/kavinhibrizy/factory-doctor-data/resolve/main/data/train_vibration.npy",
            dst_reject,
            expected_sha256=good_sha,
        )
        _check("download_rejects_http_scheme", not ok_http)

        ok_host, _ = fd_data_provider.download_and_verify_asset(
            "https://evil.example.com/train_vibration.npy",
            dst_reject,
            expected_sha256=good_sha,
        )
        _check("download_rejects_untrusted_host", not ok_host)

        # Verify official HF XetHub redirect host is allowed over HTTPS, rejected over HTTP & lookalikes
        ok_xet_https, _ = fd_data_provider._validate_url(
            "https://cas-bridge.xethub.hf.co/xet-bridge-us/example"
        )
        ok_xet_http, _ = fd_data_provider._validate_url(
            "http://cas-bridge.xethub.hf.co/xet-bridge-us/example"
        )
        ok_xet_spoof, _ = fd_data_provider._validate_url(
            "https://evil.xethub.hf.co/xet-bridge-us/example"
        )
        _check(
            "hf_xethub_redirect_allowlist_strict",
            ok_xet_https and (not ok_xet_http) and (not ok_xet_spoof),
            f"https={ok_xet_https}, http={ok_xet_http}, spoof={ok_xet_spoof}",
        )

        ok_part, _ = fd_data_provider.verify_local_asset(tmp_path / "foo.pkl.part")
        _check("verify_rejects_part_file", not ok_part)

        hf_url = fd_data_provider.resolve_asset_url(
            {"relative_path": "data/train_vibration.npy", "remote_path": "data/train_vibration.npy"},
            base_url="https://huggingface.co/datasets/kavinhibrizy/factory-doctor-data/resolve/main",
        )
        _check(
            "hf_nested_url_resolution",
            hf_url == "https://huggingface.co/datasets/kavinhibrizy/factory-doctor-data/resolve/main/data/train_vibration.npy",
            str(hf_url),
        )

        # Verify pickle pre-load SHA-256 gate
        ok_pkl_gate, err_pkl = fd_data_provider.verify_manifest_asset_before_load(
            "f_train", ROOT / "experiments" / "cache" / "F_train.pkl", ROOT / "data_manifest.json"
        )
        _check("pickle_preload_sha256_gate", ok_pkl_gate, err_pkl or "verified")

        dst_ok = tmp_path / "out_ok" / "source.bin"
        ok, err = fd_data_provider.download_and_verify_asset(
            src.as_uri(),
            dst_ok,
            expected_sha256=good_sha,
            expected_size=len(payload),
            allow_local_file_scheme=True,
        )
        _check("download_valid_sha256", ok and dst_ok.read_bytes() == payload, err or "ok")

        dst_bad = tmp_path / "out_bad" / "source.bin"
        ok_bad, err_bad = fd_data_provider.download_and_verify_asset(
            src.as_uri(),
            dst_bad,
            expected_sha256=bad_sha,
            expected_size=len(payload),
            allow_local_file_scheme=True,
        )
        leftover_parts = list((tmp_path / "out_bad").glob("*.part"))
        _check(
            "download_rejects_tampered_sha256",
            (not ok_bad) and (not dst_bad.exists()) and len(leftover_parts) == 0,
            err_bad or "expected rejection",
        )

        # Fresh empty dir with blank URLs must gracefully fall back to cloud_upload
        empty_repo = tmp_path / "fresh_clone"
        empty_repo.mkdir()
        shutil.copy2(ROOT / "data_manifest.json", empty_repo / "data_manifest.json")
        rep = fd_data_provider.provision_datasets(empty_repo, download_missing=True, base_url="")
        _check(
            "fresh_clone_no_url_fallback",
            rep["mode"] == "cloud_upload" and not rep["raw_ready"] and len(rep["missing_required"]) == 4,
            f"mode={rep['mode']}, missing={rep['missing_required']}",
        )


def test_dataset_shapes_and_alignment() -> None:
    tr_df = pd.read_csv(ROOT / "data" / "train_machines.csv")
    te_df = pd.read_csv(ROOT / "data" / "test_machines.csv")
    tr_vib = np.load(ROOT / "data" / "train_vibration.npy", mmap_mode="r")
    te_vib = np.load(ROOT / "data" / "test_vibration.npy", mmap_mode="r")
    _check("train_shape_alignment", tr_vib.shape == (20000, 2048) and len(tr_df) == 20000 and tr_vib.dtype == np.float16)
    _check("test_shape_alignment", te_vib.shape == (10000, 2048) and len(te_df) == 10000 and te_vib.dtype == np.float16)
    _check("train_ids_unique", tr_df["id"].nunique() == 20000)
    _check("test_ids_unique", te_df["id"].nunique() == 10000)


def test_healthy_ref_and_priority_parity() -> None:
    bundle = fd_core.load_bundle(ROOT / "models")
    tr_df = pd.read_csv(ROOT / "data" / "train_machines.csv")
    F_tr = pd.read_pickle(ROOT / "experiments" / "cache" / "F_train.pkl").astype(np.float32)

    live_ref = fd_phase2.compute_healthy_reference(F_tr, tr_df, bundle["ridges"])
    json_ref = fd_data_provider.load_healthy_reference_json(ROOT / "data" / "healthy_ref.json")
    _check("healthy_ref_json_loaded", json_ref is not None and json_ref["n_healthy"] == live_ref["n_healthy"] == 5821)

    max_diff = 0.0
    for col, qdict in live_ref["quantiles"].items():
        for qk, lv in qdict.items():
            jv = json_ref["quantiles"][col][qk]
            max_diff = max(max_diff, abs(lv - jv))
    _check("healthy_ref_parity", max_diff < 1e-12, f"max_diff={max_diff:.2e}")

    # Verify Health Index & Maintenance Priority parity on a real healthy & bearing sample
    tr_vib = np.load(ROOT / "data" / "train_vibration.npy", mmap_mode="r")
    for cls_name in ("healthy", "bearing_fault"):
        idx = int(tr_df.index[tr_df["label"] == cls_name][0])
        meta = tr_df.iloc[idx].to_dict()
        sig = np.asarray(tr_vib[idx], dtype=np.float32)
        out = fd_inference.predict_machine(sig, meta, bundle, use_offsets=True, F_row=F_tr.iloc[[idx]].reset_index(drop=True))
        h_live = fd_phase2.compute_health_index(out["probabilities"]["p_ens"], bundle["classes"], out["G_row"].iloc[0], live_ref)
        h_json = fd_phase2.compute_health_index(out["probabilities"]["p_ens"], bundle["classes"], out["G_row"].iloc[0], json_ref)
        p_live = fd_phase2.compute_maintenance_priority(h_live, out["probabilities"]["p_ens"], bundle["classes"])
        p_json = fd_phase2.compute_maintenance_priority(h_json, out["probabilities"]["p_ens"], bundle["classes"])
        _check(
            f"health_priority_parity_{cls_name}",
            h_live["score"] == h_json["score"] and p_live["priority"] == p_json["priority"],
            f"score={h_json['score']}, priority={p_json['priority']}",
        )


def test_oof_and_failure_analysis() -> None:
    oof_path = ROOT / "experiments" / "cache" / "oof_v5_predictions.npz"
    ok, err = fd_data_provider.validate_oof_schema(oof_path)
    _check("oof_schema_valid", ok, err or "ok")

    bundle = fd_core.load_bundle(ROOT / "models")
    tr_df = pd.read_csv(ROOT / "data" / "train_machines.csv")
    F_tr = pd.read_pickle(ROOT / "experiments" / "cache" / "F_train.pkl").astype(np.float32)
    with np.load(oof_path, allow_pickle=False) as z:
        oof_data = {k: z[k] for k in z.files}

    p_ens = oof_data["oof_ens"].astype(np.float64)
    y = oof_data["y"]
    W = oof_data["offsets"].astype(np.float64)
    f1_raw = float(f1_score(y, p_ens.argmax(axis=1), average="macro"))
    f1_off = float(f1_score(y, (np.log(p_ens + 1e-9) + W).argmax(axis=1), average="macro"))
    _check(
        "oof_f1_matches_bundle_meta",
        abs(f1_raw - bundle["cv_metrics"]["ens_raw_f1"]) < 1e-6
        and abs(f1_off - bundle["cv_metrics"]["ens_off_f1"]) < 1e-6,
        f"raw={f1_raw:.6f}, +W={f1_off:.6f}",
    )

    rep = fd_phase2.compute_oof_failure_analysis(oof_data, tr_df, F_tr, bundle["ridges"])
    _check(
        "failure_analysis_populated",
        rep["n_total"] == 20000 and rep["imbalance"]["total"] > 0 and rep["bearing"]["total"] > 0,
        f"errors_off={rep['n_errors_off']}, imb_to_h={rep['imbalance']['to_healthy_off']}, brg_mb_to_h={rep['bearing']['mb_to_healthy_off']}",
    )


def test_real_asset_comparison_and_synthetic_label() -> None:
    bundle = fd_core.load_bundle(ROOT / "models")
    tr_df = pd.read_csv(ROOT / "data" / "train_machines.csv")
    tr_vib = np.load(ROOT / "data" / "train_vibration.npy", mmap_mode="r")
    idx_h = int(tr_df.index[tr_df["label"] == "healthy"][0])
    idx_b = int(tr_df.index[tr_df["label"] == "bearing_fault"][0])
    out_h = fd_inference.predict_machine(np.asarray(tr_vib[idx_h], dtype=np.float32), tr_df.iloc[idx_h].to_dict(), bundle)
    out_b = fd_inference.predict_machine(np.asarray(tr_vib[idx_b], dtype=np.float32), tr_df.iloc[idx_b].to_dict(), bundle)
    _check(
        "real_asset_comparison_pair",
        out_h["predicted_class"] in bundle["classes"] and out_b["predicted_class"] in bundle["classes"] and tr_df.at[idx_h, "id"] != tr_df.at[idx_b, "id"],
        f"{tr_df.at[idx_h, 'id']}={out_h['predicted_class']} vs {tr_df.at[idx_b, 'id']}={out_b['predicted_class']}",
    )

    _, synth_meta = fd_inference.build_synthetic_demo_signal()
    _check("synthetic_explicitly_labeled", synth_meta.get("is_synthetic") is True and synth_meta.get("id") == "SYNTH-DEMO-01")


def test_bilingual_and_syntax() -> None:
    _check("i18n_en_id_nonempty", bool(fd_phase3.t("card_health", "en")) and bool(fd_phase3.t("card_health", "id")))
    py_compile.compile(str(ROOT / "fd_data_provider.py"), doraise=True)
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
    _check("compile_app_and_provider", True)


if __name__ == "__main__":
    test_manifest_and_hashes()
    test_download_verification_and_fallback()
    test_dataset_shapes_and_alignment()
    test_healthy_ref_and_priority_parity()
    test_oof_and_failure_analysis()
    test_real_asset_comparison_and_synthetic_label()
    test_bilingual_and_syntax()
    print("\nALL FULL-DATASET-MODE CHECKS PASSED.")
