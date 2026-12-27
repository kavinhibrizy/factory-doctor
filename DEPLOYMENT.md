# Factory Doctor — Deployment Guide (Streamlit Community Cloud)

This guide documents deploying **`kavinhibrizy/factory-doctor`** (`main`, `app.py`) to **Streamlit Community Cloud** without redistributing restricted competition datasets.

## 1. Tracked vs Ignored Assets

| Asset | Size | Tracked on GitHub? | Runtime Role |
|---|---:|---|---|
| `models/lgb_v5.txt` | ~11.9 MB | **Yes** (real LF file, no LFS) | Required — LightGBM 50% ensemble branch (protected by `.gitattributes`) |
| `models/xgb_v5.json` | ~5.8 MB | **Yes** | Required — XGBoost 50% ensemble branch |
| `models/bundle_meta.joblib` | ~6 KB | **Yes** | Required — 642 features, class order, 8 Ridge baselines, offsets `W`, verified 5-fold OOF metrics |
| `data/bearings.csv` | <1 KB | **Yes** | Required — bearing characteristic geometry |
| `data/train_vibration.npy` | ~78 MB | No (`.gitignore`) | Local full-dataset browsing & presets |
| `data/test_vibration.npy` | ~39 MB | No (`.gitignore`) | Local Test-set browsing |
| `data/train_machines.csv` | ~1.3 MB | No (`.gitignore`) | Local metadata & healthy reference quantiles |
| `data/test_machines.csv` | ~0.6 MB | No (`.gitignore`) | Local Test metadata |
| `experiments/cache/F_*.pkl` | ~76 MB | No (`.gitignore`) | Optional local speedup cache |
| `experiments/cache/oof_v5_predictions.npz` | ~1.1 MB | No (`.gitignore`) | Optional — enables row-level **Model Failure Analysis** |
| `submissions/*.csv`, `improvements/submissions/*.csv` | ~2 MB total | No (`.gitignore`, untracked) | Kept locally only |

> **Redistribution Notice:** `docs/PROBLEM_STATEMENT.md` does not grant public redistribution rights for raw competition datasets. Do **not** commit `data/*.npy` or `data/*_machines.csv` to GitHub without explicit organizer permission.

## 2. Two Runtime Modes (Automatic Detection)

### A. Cloud Upload Mode *(fresh GitHub clone — no competition datasets)*
Automatically activates when raw `data/*.npy` / `*_machines.csv` are absent:
- **Machine Monitor:** upload `.csv`/`.npy` (`2,048` samples @ `2,048 Hz`, max `5 MB`) **or** explore a clearly labeled **Synthetic Demo Waveform (`SYNTH-DEMO-01`, NOT competition data)** with interactive operating metadata inputs, real 642-feature inference, CAD schematic, Diagnostic Summary, TreeSHAP (`Explain This Diagnosis`), Ridge `excess_*` breakdown, and Signal Scope.
  - *Unavailable without local dataset:* **Machine Health Index & Maintenance Priority** (require empirical healthy P90–P99.5 quantiles from `train_machines.csv` / `F_train.pkl`) — honestly withheld rather than using fabricated thresholds.
- **Fault Injection Lab:** fully functional using uploaded signals or the clearly labeled **Synthetic Demo Baseline** (`3 × 2` scenario presets, real fault physics, `Overlay`/`Side-by-Side`/`Difference` views, and `44.1 kHz` transformed-audio sonification).
  - *Unavailable without local dataset:* preset **Asset Comparison** between competition rows.
- **Batch & Model Health:**
  - **Upload Batch Screener** scores uploaded `(N, 2048)` batches via `score_batch_chunked` with CSV export.
  - **Verified 5-Fold OOF Validation** (`0.97073` raw / `0.97204` +W), `5×5` confusion matrix, per-class Precision/Recall/F1, **Top Physics Features (Gain %)**, and **`W` Offset Adjustment** all load directly from tracked `models/bundle_meta.joblib`.
  - *Unavailable without `oof_v5_predictions.npz`:* row-level **Model Failure Analysis** (safely shows `OOF CACHE MISSING`).

### B. Full Local Dataset Mode *(local machine with `data/*.npy` & CSVs)*
Unlocks all 20,000 train / 10,000 test asset presets, empirical **Health Index & Maintenance Priority**, preset **Asset Comparison**, and full **Fleet Batch Screener** with `Open Monitor`.

## 3. Exact Streamlit Community Cloud Steps

1. Review local git changes (`git status`) and **push to `main`** when approved.
2. Open [share.streamlit.io](https://share.streamlit.io/) → **Create app**.
3. Set:
   - **Repository:** `kavinhibrizy/factory-doctor`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Expand **Advanced settings**:
   - **Python version:** select **`3.15`** (or `3.12`/`3.13`/`3.14` — `numpy==2.5.5` and `scikit-learn==1.10.0` support Python `3.12`–`3.15`; `requirements.txt` was tested on **`3.15.2`**).
5. Click **Deploy**.
6. Verify the app opens cleanly in **CLOUD UPLOAD MODE**, toggle **EN ↔ ID**, run **Explain This Diagnosis**, inject **Imbalance 1X** in **Fault Injection Lab**, and confirm **5-Fold OOF Validation** renders in **Batch & Model Health**.

## 4. Security & Validation Rules

- Uploaded `.npy` files are loaded strictly with `allow_pickle=False`.
- Server and code both enforce a `5 MB` upload limit (`.streamlit/config.toml` `maxUploadSize = 5` and `fd_inference.MAX_UPLOAD_BYTES`).
- Uploaded signals must contain exactly `2,048` finite numeric samples (`@ 2,048 Hz`); invalid lengths, `NaN`/`Inf`, non-numeric text, and unsupported extensions are rejected with user-facing messages.
- No credentials, API keys, or local filesystem paths are hardcoded in the runtime modules.

## 5. Local Verification Commands

```powershell
.\.venv\Scripts\python.exe tests/test_cloud_mode.py
.\.venv\Scripts\python.exe tests/test_phase2.py
.\.venv\Scripts\python.exe tests/test_phase3.py
.\.venv\Scripts\python.exe tests/test_phase4.py
```
