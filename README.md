# Factory Doctor · Vibration HMI

Interactive predictive-maintenance Streamlit platform (**Industrial Condition Intelligence**) for diagnosing 5 rotating-equipment conditions (`healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`) across 4 factory asset types (`pump`, `fan`, `compressor`, `conveyor_motor`).

> **Demo Environment:** Uses static competition vibration windows (`2,048` samples @ `2,048 Hz`, `1.0 s`), not a live factory SCADA feed.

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

1. **Machine Monitor** — Asset Status Strip (`DEMO ENVIRONMENT`), CAD SVG schematic with component IDs/tooltips & active sensor pulse (`DE-01` vs `MB-01`), factual Diagnostic Summary, rule-based **Machine Health Index** (`Heuristic Condition Index — Not a validated RUL estimate`) & configurable **Maintenance Priority**, on-demand native exact **TreeSHAP** (`Explain This Diagnosis`), **Ridge `excess_*` baseline breakdown**, Healthy vs Selected **sonified vibration playback**, and interactive `Waveform` / `FFT Spectrum` / `Envelope` scope.
2. **Fault Injection Lab** — Real physical fault injection with `3 × 2` scenario presets (`Healthy Base`, `Imbalance 1X`, `Misalign 2X`, `Bearing Fault`, `Looseness`, `Custom`), downloadable CSV/NPY/metadata templates with strict 5 MB validation, `Overlay` / `Side-by-Side` / `Difference` views + delta table, transformed-audio **Vibration Sonification** (with shared loudness scale), and real **Asset Comparison**.
3. **Batch & Model Health** — Chunked fleet screening with `Health Index` & `Priority` distribution/filter, CSV export, `Open Monitor`, 5-fold OOF confusion matrix & LightGBM gain importances, **`W` offset dumbbell chart & delta table**, and verified 5-fold OOF **Model Failure Analysis** (subgroup heatmaps, `Imbalance → Healthy`, and `Bearing Fault → Healthy` controlled by machine type & bearing).

Full **English / Indonesian (`EN | ID`)** bilingual toggle sits directly beside the top navigation bar.

## Project Architecture

```text
factory_doctor_round1/
├── .streamlit/config.toml   # Light industrial HMI theme + maxUploadSize = 5 MB
├── .gitattributes           # Enforces LF line endings on models/*.txt & *.json
├── app.py                   # Streamlit UI layer (3 views, EN/ID)
├── fd_core.py               # Authoritative 642-feature extractor, Ridge baselines & fault physics
├── fd_inference.py          # Streamlit-free inference, artifact check, CSV/NPY validator & chunked batch
├── fd_phase2.py             # Health Index, Priority, native TreeSHAP, excess & OOF failure analysis
├── fd_phase3.py             # Vibration sonification, signal diff, asset comparison & I18N dictionary
├── train_bundle.py          # 5-fold CV + full refit exporter into models/
├── models/                  # Exported LightGBM + XGBoost + Ridge bundle (~17.8 MB)
├── data/bearings.csv        # Bearing geometry (raw .npy/CSVs gitignored)
├── tests/                   # Unit & AppTest suites (test_phase2.py, test_phase3.py, test_phase4.py)
├── requirements.txt         # Pinned tested runtime dependencies (no PyTorch)
├── DEPLOYMENT.md            # Streamlit Community Cloud deployment guide
└── README.md
```

## Run Locally & Test (Windows PowerShell)

```powershell
cd c:\Users\KAVIN\Documents\Coding\Python\factory_doctor_round1
.\.venv\Scripts\streamlit.exe run app.py --server.port 8502
```

Run automated verification suites:

```powershell
.\.venv\Scripts\python.exe tests/test_phase2.py
.\.venv\Scripts\python.exe tests/test_phase3.py
.\.venv\Scripts\python.exe tests/test_phase4.py
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for Streamlit Community Cloud setup, dataset provisioning, and security rules.
