# Factory Doctor — Deployment Guide (Streamlit Community Cloud)

This guide documents deploying **Factory Doctor · Vibration HMI** cleanly while respecting repository size limits, model-artifact integrity, and scientific transparency.

## 1. Tracked vs Ignored Assets

| Asset | Size | Tracked in Git? | Notes |
|---|---:|---|---|
| `models/lgb_v5.txt` | ~11.9 MB | **Yes** | Pure **LF** line endings enforced by `.gitattributes` (LightGBM 4.7 rejects CRLF) |
| `models/xgb_v5.json` | ~5.8 MB | **Yes** | Native XGBoost JSON |
| `models/bundle_meta.joblib` | ~6 KB | **Yes** | Feature order, class order, Ridge baselines, offsets `W`, CV metrics |
| `data/bearings.csv` | <1 KB | **Yes** | Bearing characteristic geometry |
| `data/train_vibration.npy` | ~78 MB | No (`.gitignore`) | Required for full Monitor / Lab preset browsing |
| `data/test_vibration.npy` | ~39 MB | No (`.gitignore`) | Required for Test set browsing |
| `data/train_machines.csv` | ~1.3 MB | No (`.gitignore`) | Required for metadata & presets |
| `data/test_machines.csv` | ~0.6 MB | No (`.gitignore`) | Required for Test metadata |
| `experiments/cache/F_*.pkl` | ~75 MB | No (`.gitignore`) | Optional speedup cache (app falls back cleanly to live extraction) |
| `experiments/cache/oof_v5_predictions.npz` | ~1.1 MB | No (`.gitignore`) | Enables verified 5-fold OOF **Model Failure Analysis** panel |

> **Important:** Do **not** replace `models/*.txt` or `models/*.json` with Git LFS pointers unless LFS pulling is configured on the deployment host. `fd_inference.verify_model_artifacts()` checks for LFS pointers and CRLF corruption at startup.

## 2. Streamlit Community Cloud Setup

1. Push the repository to GitHub (confirm `.gitattributes` is committed so `models/lgb_v5.txt` keeps LF line endings).
2. In Streamlit Community Cloud:
   - **Repository:** your GitHub fork/repo
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version:** `3.12`–`3.15` (tested on **`3.15.2`** with pinned wheels in `requirements.txt`)
3. Dependencies are pinned in `requirements.txt` (PyTorch-free, lean install).
4. Upload guardrail is enforced in both `.streamlit/config.toml` (`maxUploadSize = 5`) and `fd_inference.py` (`MAX_UPLOAD_BYTES = 5 MB`).

## 3. Dataset Provisioning Options for Public Deploy

Because the raw competition `.npy` arrays (~117 MB total) are gitignored:
- **Option A (Recommended for demos):** Build a compact representative sample bundle (e.g. 200 balanced train rows + 100 test rows) hosted in a dedicated `data/sample/` path or external object storage / Hugging Face Dataset and download on first startup.
- **Option B (Local / private server):** Place the original `train_machines.csv`, `test_machines.csv`, `train_vibration.npy`, `test_vibration.npy` in `data/` and optionally `F_train.pkl`, `F_test.pkl`, `oof_v5_predictions.npz` in `experiments/cache/`.
- Without the competition dataset files, `app.py` reports a clear, actionable startup message instead of crashing with a traceback.

## 4. Local Clean-Environment Verification

```powershell
# Create clean venv & install pinned dependencies
uv venv --python 3.15
uv pip install --python .\.venv\Scripts\python.exe --only-binary=:all: -r requirements.txt

# Verify artifacts, unit tests, and integration tests
.\.venv\Scripts\python.exe tests/test_phase2.py
.\.venv\Scripts\python.exe tests/test_phase3.py
.\.venv\Scripts\python.exe tests/test_phase4.py

# Launch application
.\.venv\Scripts\streamlit.exe run app.py --server.port 8502
```

## 5. Measured Runtime Benchmarks (Local Windows Desktop)

- Model bundle load (`lgb_v5.txt` + `xgb_v5.json` + `bundle_meta.joblib`): **`~1.50 s`**
- Single-signal feature extraction + 50/50 ensemble inference: **`~0.16–0.17 s`**
- Model artifacts total size on disk: **`~17.8 MB`**
- Native exact TreeSHAP additivity error: LightGBM **`3.55e-15`**, XGBoost **`9.26e-07`**

## 6. Security & Validation Rules

- Uploaded `.npy` files are loaded strictly with `allow_pickle=False`.
- Uploaded `.csv`/`.npy` signals must be exactly `2,048` finite numeric samples (`@ 2,048 Hz`), max `5 MB`.
- Invalid lengths, `NaN`/`Inf`, non-numeric values, and unsupported extensions are rejected with user-facing messages (no silent padding, truncation, or zero-filling).
