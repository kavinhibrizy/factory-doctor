# Factory Doctor — Deployment Guide (Streamlit Community Cloud)

This guide documents deploying **`kavinhibrizy/factory-doctor`** (`main`, `app.py`) to **Streamlit Community Cloud** with both **Full Dataset Mode** (via verified external public storage) and **Fallback Cloud Upload Mode**.

## 1. Asset Inventory & Hosting Strategy

Large binary competition datasets and feature caches are **not** committed directly to Git (keeping the repository lean at **`~20 MB`** instead of **`~222 MB`**). Instead, `fd_data_provider.py` + `data_manifest.json` support deterministic, SHA-256-verified downloads from public storage (such as a **Hugging Face Dataset** or **GitHub Release**):

| Asset | Size | Tracked on GitHub? | Runtime Role |
|---|---:|---|---|
| `models/lgb_v5.txt` | `12.49 MB` | **Yes** (real LF file, no LFS) | Required — LightGBM 50% ensemble branch (`.gitattributes` enforces LF) |
| `models/xgb_v5.json` | `6.12 MB` | **Yes** | Required — XGBoost 50% ensemble branch |
| `models/bundle_meta.joblib` | `5.9 KB` | **Yes** | Required — 642 features, class order, 8 Ridge baselines, offsets `W`, verified 5-fold OOF metrics |
| `data/bearings.csv` | `232 B` | **Yes** | Required — bearing characteristic geometry |
| `data/healthy_ref.json` | `1.3 KB` | Pending approval | Compact empirical `P50–P99.5` quantiles from `5,821` healthy train rows (exact match to `fd_phase2.compute_healthy_reference`) |
| `data_manifest.json` | `3.5 KB` | Pending approval | Versioned manifest with exact byte sizes and SHA-256 digests (`FD_DATA_BASE_URL`) |
| `data/train_vibration.npy` | `81.92 MB` | No (`.gitignore`, manifest) | External public storage — Train monitor, presets, Asset Comparison, Batch scanner |
| `data/test_vibration.npy` | `40.96 MB` | No (`.gitignore`, manifest) | External public storage — Test monitor & Batch scanner |
| `data/train_machines.csv` | `1.42 MB` | No (`.gitignore`, manifest) | External public storage — Train metadata & Failure Analysis |
| `data/test_machines.csv` | `0.60 MB` | No (`.gitignore`, manifest) | External public storage — Test metadata |
| `experiments/cache/oof_v5_predictions.npz` | `1.12 MB` | No (`.gitignore`, manifest) | External public storage — verified 5-fold OOF **Model Failure Analysis** |
| `experiments/cache/F_train.pkl` | `50.73 MB` | No (`.gitignore`, manifest) | Optional speed cache + Failure Analysis feature-delta medians |
| `experiments/cache/F_test.pkl` | `25.37 MB` | No (`.gitignore`, manifest) | Optional speed cache for Test batch scanning |
| `submissions/*.csv`, `improvements/submissions/*.csv` | ~2 MB | No (`.gitignore`, untracked) | Kept locally only — never published |

> **Permission Note:** `docs/PROBLEM_STATEMENT.md` does not record redistribution permission text. Before publishing raw datasets or derived caches to an external public host, confirm the organizer's redistribution grant covers those exact files (raw datasets vs derived `F_*.pkl` / `oof_v5_predictions.npz` / `healthy_ref.json`).

## 2. Two Runtime Modes (Automatic Detection)

### A. Full Dataset Mode *(local files OR verified download via `FD_DATA_BASE_URL`)*
Automatically activates when `train_machines.csv`, `test_machines.csv`, `train_vibration.npy`, and `test_vibration.npy` are present (either locally or downloaded & SHA-256-verified once per container):
- **Machine Monitor:** full 20,000 train / 10,000 test asset browser, empirical **Machine Health Index & Maintenance Priority**, CAD schematic, Diagnostic Summary, TreeSHAP (`Explain This Diagnosis`), Ridge `excess_*` breakdown, and Signal Scope.
- **Fault Injection Lab:** real asset presets, fault physics, `Overlay`/`Side-by-Side`/`Difference` views, `44.1 kHz` transformed-audio sonification, and real two-signal **Asset Comparison**.
- **Batch & Model Health:** full **Fleet Batch Screener** with `Open Monitor`, verified **5-Fold OOF Validation** (`0.97073` raw / `0.97204` +W), and — when `oof_v5_predictions.npz` + `F_train.pkl` are present — verified **Model Failure Analysis**.

### B. Fallback Cloud Upload Mode *(when datasets are absent or download fails)*
Automatically activates with zero crashes and never silently substitutes synthetic data for real competition rows:
- **Machine Monitor:** upload `.csv`/`.npy` (`2,048` samples @ `2,048 Hz`, max `5 MB`) or explore the clearly labeled **Synthetic Demo Waveform (`SYNTH-DEMO-01`)**. If `data/healthy_ref.json` is present, **Machine Health Index & Maintenance Priority** remain powered by the exact verified `5,821` healthy training quantiles; otherwise they display `DATASET REQUIRED`.
- **Fault Injection Lab:** full fault physics, templates, diff views, and `44.1 kHz` sonification; preset **Asset Comparison** displays `DATASET REQUIRED`.
- **Batch & Model Health:** upload batch screener + verified 5-fold OOF metrics from `bundle_meta.joblib`; row-level **Model Failure Analysis** displays `OOF CACHE MISSING` when `oof_v5_predictions.npz` / `F_train.pkl` are absent.

## 3. Enabling Full Dataset Mode on Streamlit Community Cloud

1. After confirming organizer redistribution scope, upload the authorized files (exact filenames matching `data_manifest.json`) to a public **Hugging Face Dataset** or **GitHub Release** (no personal token required).
2. Verify every uploaded file's SHA-256 matches `data_manifest.json`.
3. Open [share.streamlit.io](https://share.streamlit.io/) → **Create app**:
   - **Repository:** `kavinhibrizy/factory-doctor`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. In **Advanced settings → Secrets**, configure the public base URL (no credentials needed for public hosting):
   ```toml
   FD_DATA_BASE_URL = "https://<public-host>/<dataset-or-release-base-url>"
   ```
5. Select **Python version** (`3.12`–`3.15`; `requirements.txt` was verified on Windows Python `3.15.2` — Linux/Streamlit Cloud runtime must be verified after deploy).
6. Click **Deploy** and verify:
   - First cold load downloads and SHA-256-verifies each configured file once into the container filesystem.
   - All three views render cleanly, including **Machine Health Index & Maintenance Priority**, **Asset Comparison**, and **Model Failure Analysis**.
   - **EN ↔ ID** toggle works across both modes.

## 4. Estimated Cloud Memory & Storage

- **Git clone size:** `~20 MB` (raw binaries stay outside Git history).
- **Downloaded dataset disk footprint:** `~125 MB` raw only (`train/test` `.npy` + `.csv`), or `~202 MB` including `F_train.pkl`, `F_test.pkl`, and `oof_v5_predictions.npz`.
- **Runtime RAM (approx.):** `~300–550 MB` using `mmap_mode="r"` for `.npy` arrays (safe within Streamlit Community Cloud's `1 GB` community limit; optional `F_train.pkl`/`F_test.pkl` add `~76 MB` if loaded).

## 5. Security & Validation Rules

- Uploaded `.npy` files and `oof_v5_predictions.npz` are loaded strictly with `allow_pickle=False`.
- Downloaded assets are streamed to `.part` temp files and atomically replaced only after exact byte-size and SHA-256 verification.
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
