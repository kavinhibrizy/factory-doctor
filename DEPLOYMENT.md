# Factory Doctor — Deployment Guide (Streamlit Community Cloud)

This guide documents deploying **`kavinhibrizy/factory-doctor`** (`main`, `app.py`) to **Streamlit Community Cloud** directly from the repository — **no external storage or `FD_DATA_BASE_URL` secret is required**.

## 1. Tracked Repository Assets

All authorized competition datasets, derived reference/validation caches, and model artifacts are stored directly inside the Git repository (every individual file is below GitHub's `100 MB` limit; submission CSVs remain excluded via `.gitignore`):

| Asset | Size | Tracked on GitHub? | Runtime Role |
|---|---:|---|---|
| `models/lgb_v5.txt` | `12.49 MB` | **Yes** (pure LF, no LFS) | Required — LightGBM 50% ensemble branch (`.gitattributes` enforces LF) |
| `models/xgb_v5.json` | `6.12 MB` | **Yes** | Required — XGBoost 50% ensemble branch |
| `models/bundle_meta.joblib` | `5.9 KB` | **Yes** | Required — 642 features, class order, 8 Ridge baselines, offsets `W`, verified 5-fold OOF metrics |
| `data/bearings.csv` | `232 B` | **Yes** | Required — bearing characteristic geometry |
| `data/train_vibration.npy` | `81.92 MB` (`78.13 MiB`) | **Yes** *(GitHub soft warn >50 MiB)* | Train monitor, Asset Comparison, presets, Batch scanner |
| `data/test_vibration.npy` | `40.96 MB` (`39.06 MiB`) | **Yes** | Test monitor & Batch scanner |
| `data/train_machines.csv` | `1.42 MB` | **Yes** | Train metadata, Asset Comparison, Failure Analysis |
| `data/test_machines.csv` | `0.60 MB` | **Yes** | Test metadata & Batch scanner |
| `data/healthy_ref.json` | `1.3 KB` | **Yes** | Compact empirical `P50–P99.5` healthy quantiles (`5,821` train rows) |
| `experiments/cache/oof_v5_predictions.npz` | `1.12 MB` | **Yes** | Verified 5-fold OOF **Model Failure Analysis** |
| `experiments/cache/F_train.pkl` | `50.73 MB` (`48.38 MiB`) | **Yes** *(SHA-256 verified pre-load)* | Train presets, live Health Index & Failure Analysis delta medians |
| `experiments/cache/F_test.pkl` | `25.37 MB` (`24.20 MiB`) | **Yes** *(SHA-256 verified pre-load)* | Test batch speed cache |
| `submissions/*.csv`, `improvements/submissions/*.csv` | ~2 MB | No (`.gitignore`) | Kept locally only — never committed |

> **Resulting repository footprint:** `~20.1 MB` existing repo + `~202.1 MB` (`~192.8 MiB`) data/cache assets ≈ **`~222 MB`** total.

## 2. Runtime Modes (Automatic Local Detection)

- **Full Dataset Mode (default when deployed from this repo):** loads all datasets directly from `data/` and `experiments/cache/` (`mmap_mode="r"` for `.npy`), verifies SHA-256 of `F_train.pkl` and `F_test.pkl` immediately before `pd.read_pickle`, validates `oof_v5_predictions.npz` schema with `allow_pickle=False`, and enables:
  - **Machine Monitor** (20,000 train / 10,000 test windows, **Machine Health Index & Maintenance Priority**, TreeSHAP, Ridge `excess_*`, Signal Scope)
  - **Fault Injection Lab** (real asset presets, fault physics, `Overlay`/`Side-by-Side`/`Difference`, `44.1 kHz` sonification, real two-signal **Asset Comparison**)
  - **Batch & Model Health** (full Fleet Batch Screener + `Open Monitor`, verified **5-Fold OOF Validation**, verified **Model Failure Analysis**)
- **Fallback Cloud Upload Mode:** remains automatically preserved if optional or raw dataset files are absent in any trimmed copy (supports `.csv`/`.npy` uploads and clearly labeled synthetic demo waveforms `SYNTH-DEMO-01`).

## 3. Exact Streamlit Community Cloud Steps

1. Open [share.streamlit.io](https://share.streamlit.io/) → **Create app**.
2. Configure:
   - **Repository:** `kavinhibrizy/factory-doctor`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Under **Advanced settings**, select **Python version** (`3.12`–`3.15`; `requirements.txt` was verified on Windows Python `3.15.2` — verify Linux startup after first deploy).
4. **No secrets or `FD_DATA_BASE_URL` needed.** Click **Deploy**.

## 4. Measured Memory Profile (Windows RSS)

- Baseline + model bundle: `~306 MB`
- With CSVs + `mmap_mode="r"` `.npy` arrays: `~309 MB`
- With `F_train.pkl` + `F_test.pkl` + `oof_v5_predictions.npz`: `~385 MB`
- After `compute_oof_failure_analysis`: `~400 MB` peak (`~480–540 MB` estimated with Streamlit server overhead — within Streamlit Community Cloud's `1 GB` limit).

## 5. Security & Validation Guarantees

- `F_train.pkl` and `F_test.pkl` pass exact `data_manifest.json` SHA-256 verification immediately before `pd.read_pickle()`.
- Uploaded `.npy` files and `oof_v5_predictions.npz` load strictly with `allow_pickle=False`.
- `5 MB` upload limit enforced in both `.streamlit/config.toml` and `fd_inference.MAX_UPLOAD_BYTES`.
- No API keys, tokens, or personal local paths are hardcoded.

## 6. Local Verification Commands

```powershell
.\.venv\Scripts\python.exe tests/test_full_dataset_mode.py
.\.venv\Scripts\python.exe tests/test_cloud_mode.py
.\.venv\Scripts\python.exe tests/test_phase2.py
.\.venv\Scripts\python.exe tests/test_phase3.py
.\.venv\Scripts\python.exe tests/test_phase4.py
```
