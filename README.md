# Factory Doctor · Vibration HMI

Interactive predictive-maintenance Streamlit platform (**Industrial Condition Intelligence**) for diagnosing 5 rotating-equipment conditions (`healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`) across 4 factory asset types (`pump`, `fan`, `compressor`, `conveyor_motor`).

> **Demo Environment:** Uses static vibration windows (`2,048` samples @ `2,048 Hz`, `1.0 s`), **not** a live factory SCADA feed. Automatically runs in **Full Dataset Mode** when the authorized competition datasets are present locally (or downloaded & SHA-256-verified via `FD_DATA_BASE_URL` + `data_manifest.json`), and falls back gracefully to **Cloud Upload Mode** (user-uploaded `.csv`/`.npy` files and clearly labeled synthetic demo waveforms) otherwise.

## Model Performance (Verified 5-Fold OOF)

Pure NumPy/SciPy physics pipeline (`634` signal, FFT, Hilbert envelope & burst features + `8` healthy-baseline Ridge `excess_*` features = **`642` features**), paired with a PyTorch-free **50/50 LightGBM + XGBoost** ensemble (`StratifiedKFold(5, shuffle=True, random_state=2026)`):

| Model | OOF Macro-F1 |
|---|---:|
| LightGBM (raw) | `0.97073` |
| XGBoost (raw) | `0.97072` |
| Ensemble (raw) | `0.97073` |
| **Ensemble + offsets `W`** | **`0.97204`** |

- Best Public LB (`v6 s1.5`, distinct evaluation context from OOF): **`0.9851`**
- Per-class probability-space log-odds offsets `W`: `[0.65, -0.65, -0.55, 0.15, -0.45]` for `['bearing_fault', 'healthy', 'imbalance', 'looseness', 'misalignment']`
- Inference time (cold bundle load / single signal): **`1.50 s`** / **`~0.16–0.17 s`**

## Three Primary Views

1. **Machine Monitor** — Asset Status Strip, CAD SVG schematic with component IDs/tooltips & active sensor pulse (`DE-01` vs `MB-01`), factual Diagnostic Summary, on-demand native exact **TreeSHAP** (`Explain This Diagnosis`), **Ridge `excess_*` baseline breakdown**, and interactive `Waveform` / `FFT Spectrum` / `Envelope` scope. *(With local training dataset: adds `44.1 kHz` **sonified vibration playback**, empirical rule-based **Machine Health Index**, and configurable **Maintenance Priority**. In Cloud Upload Mode, `44.1 kHz` sonification is available in **Fault Injection Lab**.)*
2. **Fault Injection Lab** — Physical fault injection with `3 × 2` scenario presets (`Healthy Base`, `Imbalance 1X`, `Misalign 2X`, `Bearing Fault`, `Looseness`, `Custom`), downloadable CSV/NPY/metadata templates (`max 5 MB`, strict validation), `Overlay` / `Side-by-Side` / `Difference` views + delta table, and `44.1 kHz` transformed-audio **Vibration Sonification**. *(With local training dataset: adds preset **Asset Comparison**.)*
3. **Batch & Model Health** — Chunked batch scoring (upload `.npy`/`.csv` in Cloud Mode or screen `50/100/250` local assets with `Health Index`, `Priority` & `Open Monitor`), CSV export, verified **5-Fold OOF Validation** (`5×5` confusion matrix + per-class metrics), **Top Physics Features (Gain %)**, and **`W` Offset Adjustment**. *(With local `oof_v5_predictions.npz`: adds row-level **Model Failure Analysis**.)*

Full **English / Indonesian (`EN | ID`)** bilingual toggle sits directly beside the top navigation bar.

## Project Structure

```text
factory_doctor_round1/
├── .streamlit/config.toml   # Light industrial HMI theme + maxUploadSize = 5 MB
├── .gitattributes           # Enforces LF line endings on models/*.txt & *.json
├── app.py                   # Streamlit UI (Full Dataset Mode & Cloud Upload Mode)
├── fd_core.py               # Authoritative 642-feature extractor, Ridge baselines & fault physics
├── fd_data_provider.py      # Deterministic dataset provisioning & SHA-256 verification
├── fd_inference.py          # Streamlit-free inference, synthetic demo, validator & chunked batch
├── fd_phase2.py             # Health Index, Priority, native TreeSHAP, excess & OOF failure analysis
├── fd_phase3.py             # 44.1 kHz sonification, signal diff, asset comparison & EN/ID I18N
├── data_manifest.json       # Versioned manifest (sizes + SHA-256 digests; URLs via FD_DATA_BASE_URL)
├── train_bundle.py          # 5-fold CV + full refit exporter into models/
├── models/                  # Exported LightGBM + XGBoost + Ridge bundle (~18.6 MB)
├── data/bearings.csv        # Bearing geometry (raw .npy/CSVs & submissions gitignored)
├── data/healthy_ref.json    # Compact empirical P50-P99.5 healthy quantiles (5,821 train rows)
├── tests/                   # test_full_dataset_mode.py, test_cloud_mode.py, test_phase2..4.py
├── requirements.txt         # Pinned PyTorch-free dependencies (tested on Python 3.15.2)
├── DEPLOYMENT.md            # Streamlit Community Cloud deployment guide
└── README.md
```

## Run Locally & Test (Windows PowerShell)

```powershell
cd <path-to-repo>
.\.venv\Scripts\streamlit.exe run app.py --server.port 8502
```

Run automated verification suites:

```powershell
.\.venv\Scripts\python.exe tests/test_full_dataset_mode.py
.\.venv\Scripts\python.exe tests/test_cloud_mode.py
.\.venv\Scripts\python.exe tests/test_phase2.py
.\.venv\Scripts\python.exe tests/test_phase3.py
.\.venv\Scripts\python.exe tests/test_phase4.py
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for Streamlit Community Cloud deployment steps, dataset redistribution notes, and security rules.
