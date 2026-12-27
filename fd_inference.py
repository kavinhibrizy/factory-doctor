"""Reusable, Streamlit-free inference, validation, template, and batch-scoring layer.

Separates pure ML/data logic from app.py so every function can be unit-tested,
reused outside Streamlit, and safely validated before UI rendering.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import fd_core

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "experiments" / "cache"

MODEL_VERSION = "v5-lgb-xgb-50-50"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB upload guardrail

REQUIRED_MODEL_FILES = ("bundle_meta.joblib", "lgb_v5.txt", "xgb_v5.json")
TEMPLATE_META_COLS = (
    "id",
    "machine_type",
    "rpm",
    "load_pct",
    "power_kw",
    "bearing_model",
    "sensor_mount",
    "age_years",
    "temperature_c",
)


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(128)
        return head.startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False


def verify_model_artifacts(
    model_dir: Path = MODEL_DIR,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Verify required model & bearing artifacts exist, are real files (not LFS pointers), and use LF."""
    issues: list[str] = []
    warnings: list[str] = []
    files: dict[str, dict[str, Any]] = {}

    for fname in REQUIRED_MODEL_FILES:
        fpath = model_dir / fname
        if not fpath.exists():
            issues.append(f"Missing required model artifact: {fpath.name}")
            files[fname] = {"exists": False, "size_bytes": 0}
            continue
        size = int(fpath.stat().st_size)
        is_lfs = _is_lfs_pointer(fpath)
        files[fname] = {"exists": True, "size_bytes": size, "is_lfs_pointer": is_lfs}
        if size == 0:
            issues.append(f"Model artifact is empty: {fpath.name}")
        elif is_lfs:
            issues.append(
                f"Model artifact {fpath.name} is a Git LFS pointer, not actual weights. Run `git lfs pull`."
            )
        elif fname.endswith(".txt"):
            raw_head = fpath.read_bytes()[:4096]
            if b"\r\n" in raw_head:
                warnings.append(
                    f"{fpath.name} contains CRLF line endings; LightGBM requires LF (see .gitattributes)."
                )

    brg_path = data_dir / "bearings.csv"
    if not brg_path.exists():
        issues.append("Missing bearing geometry table: data/bearings.csv")
        files["bearings.csv"] = {"exists": False, "size_bytes": 0}
    else:
        files["bearings.csv"] = {"exists": True, "size_bytes": int(brg_path.stat().st_size)}

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "files": files,
        "model_dir": str(model_dir),
        "model_version": MODEL_VERSION,
    }


def build_synthetic_demo_signal(
    machine_type: str = "pump",
    rpm: float = 1500.0,
    bearing_model: str = "6205",
    load_pct: float = 60.0,
    sensor_mount: str = "bearing_housing",
    temperature_c: float = 48.0,
    age_years: float = 3.0,
    power_kw: float = 22.0,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a clearly labeled deterministic SYNTHETIC demo waveform (NOT competition data).

    Used ONLY when raw competition datasets are absent (Cloud Upload Mode) so visitors can
    test live 642-feature inference, fault injection, CAD schematics, and sonification.
    Never used to calculate or claim validation metrics.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(fd_core.FS, dtype=np.float32) / float(fd_core.FS)
    f1 = float(rpm) / 60.0
    load_scale = 0.04 + 0.03 * (float(load_pct) / 100.0)
    sig = (
        load_scale * np.sin(2.0 * np.pi * f1 * t)
        + (0.22 * load_scale) * np.sin(2.0 * np.pi * 2.0 * f1 * t + 0.4)
        + (0.10 * load_scale) * np.sin(2.0 * np.pi * 3.0 * f1 * t + 0.9)
        + 0.008 * np.sin(2.0 * np.pi * 50.0 * t + 0.2)
        + rng.normal(0.0, 0.025, size=fd_core.FS)
    ).astype(np.float32)
    meta = {
        "id": "SYNTH-DEMO-01",
        "machine_type": str(machine_type),
        "rpm": float(rpm),
        "load_pct": float(load_pct),
        "power_kw": float(power_kw),
        "bearing_model": str(bearing_model),
        "sensor_mount": str(sensor_mount),
        "age_years": float(age_years),
        "temperature_c": float(temperature_c),
        "is_synthetic": True,
    }
    return sig, meta


def bearing_row_for(bundle: dict[str, Any], bearing_model: str) -> dict[str, Any]:
    bdf = bundle["bearings"]
    hit = bdf[bdf["bearing_model"] == str(bearing_model)]
    return hit.iloc[0].to_dict() if not hit.empty else bdf.iloc[0].to_dict()


def validate_and_parse_signals(
    raw: bytes,
    filename: str,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    expected_len: int = fd_core.FS,
) -> tuple[np.ndarray | None, str | None]:
    """Strictly validate and parse uploaded .npy or .csv vibration bytes into (N, 2048) float32."""
    try:
        if not raw:
            return None, "Uploaded file is empty."
        if len(raw) > max_bytes:
            return None, f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit ({len(raw) / (1024 * 1024):.1f} MB)."

        name = str(filename or "").lower()
        if name.endswith(".npy"):
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
            if arr.dtype.kind not in ("f", "i", "u"):
                return None, "Unsupported NPY dtype. Expected numeric float32/float64 array."
            arr = np.asarray(arr, dtype=np.float32)
        elif name.endswith(".csv"):
            df_up = pd.read_csv(io.BytesIO(raw), header=None, dtype=str)
            if df_up.empty:
                return None, "CSV file contains no data rows."
            first_num = pd.to_numeric(df_up.iloc[0], errors="coerce")
            if first_num.isna().all() and len(df_up) > 1:
                df_up = df_up.iloc[1:].reset_index(drop=True)
            num = df_up.apply(pd.to_numeric, errors="coerce")
            if num.isna().any().any():
                n_bad = int(num.isna().sum().sum())
                return None, f"Uploaded CSV contains {n_bad} missing or non-numeric value(s)."
            arr = np.asarray(num.values, dtype=np.float32)
        else:
            return None, "Unsupported file format. Upload a .npy or .csv file."

        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim == 2 and arr.shape[1] == 1 and arr.shape[0] > 1:
            arr = arr.T
        if arr.ndim != 2 or arr.shape[0] == 0:
            return None, f"Invalid array shape {tuple(arr.shape)}. Expected ({expected_len},) or (N, {expected_len})."
        if arr.shape[1] != expected_len:
            return (
                None,
                f"Invalid signal length: got {arr.shape[1]} samples, expected {expected_len} samples (@ {expected_len} Hz).",
            )
        if not np.isfinite(arr).all():
            return None, "Uploaded signal contains non-finite values (NaN or Inf)."
        return arr, None
    except ValueError:
        return None, "Invalid or unsafe file content. Pickled objects are not allowed; use the provided templates."
    except Exception:
        return None, "Could not parse uploaded file. Verify the format matches the downloadable CSV/NPY template."


def build_input_templates(sig: np.ndarray, meta_row: dict[str, Any]) -> dict[str, bytes]:
    """Generate schema-compliant CSV, NPY, and metadata CSV templates."""
    sig_f32 = np.asarray(sig, dtype=np.float32).reshape(fd_core.FS)
    csv_buf = io.StringIO()
    np.savetxt(csv_buf, sig_f32[:, None], fmt="%.6f")
    npy_buf = io.BytesIO()
    np.save(npy_buf, sig_f32, allow_pickle=False)
    meta_df = pd.DataFrame([{c: meta_row.get(c, "") for c in TEMPLATE_META_COLS}])
    return {
        "vib_csv": csv_buf.getvalue().encode("utf-8"),
        "vib_npy": npy_buf.getvalue(),
        "meta_csv": meta_df.to_csv(index=False).encode("utf-8"),
    }


def predict_machine(
    signal: np.ndarray,
    metadata: dict[str, Any],
    bundle: dict[str, Any],
    *,
    use_offsets: bool = True,
    F_row: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Unified single-machine inference interface preserving exact 642-feature pipeline."""
    sig = np.asarray(signal, dtype=np.float32).reshape(-1)
    if sig.shape[0] != fd_core.FS:
        raise ValueError(f"Expected {fd_core.FS} samples, got {sig.shape[0]}.")
    if not np.isfinite(sig).all():
        raise ValueError("Signal contains non-finite values (NaN or Inf).")

    if F_row is None:
        F_use = fd_core.extract_634_features(sig[None, :], pd.DataFrame([metadata]), bundle["bearings"])
    else:
        F_use = F_row.iloc[[0]].reset_index(drop=True)

    G_row = fd_core.apply_healthy_ridges(F_use, bundle["ridges"])
    pred = fd_core.predict_from_642(G_row, bundle, use_offsets=use_offsets)
    diag = fd_core.compute_signal_diagnostics(sig, float(metadata["rpm"]), bearing_row_for(bundle, str(metadata["bearing_model"])))

    return {
        "predicted_class": str(pred["pred_label"][0]),
        "predicted_idx": int(pred["pred_idx"][0]),
        "probabilities": {
            "p_lgb": pred["p_lgb"][0],
            "p_xgb": pred["p_xgb"][0],
            "p_ens": pred["p_ens"][0],
        },
        "pred": pred,
        "F_row": F_use,
        "G_row": G_row,
        "diag": diag,
        "model_version": MODEL_VERSION,
    }


def score_batch_chunked(
    vib: np.ndarray | None,
    meta_df: pd.DataFrame,
    bundle: dict[str, Any],
    *,
    F_cache: pd.DataFrame | None = None,
    chunk_size: int = 50,
    use_offsets: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run batch inference in chunks without holding all intermediate 634-feature frames."""
    n = len(meta_df)
    if n == 0:
        raise ValueError("Batch metadata DataFrame is empty.")
    n_c = len(bundle["classes"])
    chunk_size = max(1, int(chunk_size))

    p_lgb_all = np.zeros((n, n_c), dtype=np.float64)
    p_xgb_all = np.zeros((n, n_c), dtype=np.float64)
    p_ens_all = np.zeros((n, n_c), dtype=np.float64)
    pred_idx_all = np.zeros(n, dtype=np.int64)
    pred_lbl_all: list[str] = []
    G_parts: list[pd.DataFrame] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sub_meta = meta_df.iloc[start:end].reset_index(drop=True)
        if F_cache is not None:
            F_chunk = F_cache.iloc[start:end].reset_index(drop=True)
        else:
            if vib is None:
                raise ValueError("Either `F_cache` or `vib` array must be provided.")
            x_chunk = np.asarray(vib[start:end], dtype=np.float32)
            F_chunk = fd_core.extract_634_features(x_chunk, sub_meta, bundle["bearings"])

        G_chunk = fd_core.apply_healthy_ridges(F_chunk, bundle["ridges"])
        pred_c = fd_core.predict_from_642(G_chunk, bundle, use_offsets=use_offsets)
        p_lgb_all[start:end] = pred_c["p_lgb"]
        p_xgb_all[start:end] = pred_c["p_xgb"]
        p_ens_all[start:end] = pred_c["p_ens"]
        pred_idx_all[start:end] = pred_c["pred_idx"]
        pred_lbl_all.extend(pred_c["pred_label"])
        # Keep only compact columns needed for Health Index / Priority (drops ~635 unused cols!)
        keep_cols = [c for c in ("log_rms", "crest", "kurt", "e450_kurt", "excess_x1b", "excess_x2b", "excess_x3b") if c in G_chunk.columns]
        G_parts.append(G_chunk[keep_cols])

        if progress_cb is not None:
            progress_cb(end, n)

    if not np.isfinite(p_ens_all).all():
        raise RuntimeError("Non-finite probability encountered during batch inference.")

    return {
        "p_lgb": p_lgb_all,
        "p_xgb": p_xgb_all,
        "p_ens": p_ens_all,
        "pred_idx": pred_idx_all,
        "pred_label": pred_lbl_all,
        "health_features": pd.concat(G_parts, ignore_index=True),
        "model_version": MODEL_VERSION,
    }
