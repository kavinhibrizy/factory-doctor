# Factory Doctor · Vibration HMI

Interactive predictive-maintenance Streamlit console for diagnosing 5 rotating-equipment conditions (`healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`) across 4 factory asset types (`pump`, `fan`, `compressor`, `conveyor_motor`).

## Model Performance (5-Fold OOF)

Pure NumPy/SciPy physics pipeline (`634` signal, FFT, Hilbert envelope & burst features + `8` healthy-baseline Ridge `excess_*` features = **`642` features**), paired with a PyTorch-free **50/50 LightGBM + XGBoost** ensemble trained via [`train_bundle.py`](train_bundle.py) (`StratifiedKFold(5, shuffle=True, random_state=2026)`):

| Model | OOF Macro-F1 |
|---|---|
| LightGBM (raw) | `0.97073` |
| XGBoost (raw) | `0.97072` |
| Ensemble (raw) | `0.97073` |
| **Ensemble + offsets `W`** | **`0.97204`** |

- Per-class offsets `W`: `[0.65, -0.65, -0.55, 0.15, -0.45]` for `['bearing_fault', 'healthy', 'imbalance', 'looseness', 'misalignment']`
- Agreement vs `submissions/submission_v6_improved.csv`: **`99.80%`**
- Single-signal feature extraction runtime: **`~0.064s`**

## Streamlit Views

1. **Machine Monitor** — Select real `Train`/`Test` assets or 5 textbook fault presets + `Random`, inspect live CAD SVG machine schematics (reactive sensor mount & fault overlays), ensemble consensus, `1X–6X` harmonic amplitudes, and interactive `Waveform` / `FFT Spectrum` / `Envelope` scope.
2. **Fault Injection Lab** — Start from a clean healthy baseline (or upload `.npy`/`.csv`, 2,048 samples), trigger fault scenarios (`+1X`, `+2X`, `+BRG`, `+LSE`) or tweak sliders and operating conditions, and watch the schematic, diagnosis, deltas, and Baseline vs Injected spectrum update live.
3. **Batch & Model Health** — Screen 50/100/250 machines, export CSV reports, jump directly into **Machine Monitor** via `Open Monitor`, and inspect 5-fold OOF metrics, confusion matrix, and top LightGBM feature importances.

## Project Structure

```text
factory_doctor_round1/
├── .streamlit/              # Light industrial HMI theme config
├── data/                    # bearing geometry (tracked) + raw datasets (ignored)
│   └── bearings.csv
├── docs/                    # Problem statement & references
│   └── PROBLEM_STATEMENT.md
├── improvements/            # Experiment scripts, logs & v3–v6 submissions
├── models/                  # Exported LightGBM + XGBoost + Ridge bundle (~18 MB)
│   ├── lgb_v5.txt
│   ├── xgb_v5.json
│   └── bundle_meta.joblib
├── notebooks/               # Exploration & training Jupyter notebooks
├── submissions/             # Final & previous submission CSVs
├── app.py                   # Streamlit HMI entrypoint
├── fd_core.py               # 642-feature extractor, inference & fault injector
├── train_bundle.py          # 5-fold CV + full refit exporter into models/
├── requirements.txt         # Lean runtime dependencies (no PyTorch)
└── README.md
```

> Large datasets (`data/*.npy`, `data/train_machines.csv`, `data/test_machines.csv`), feature caches (`experiments/cache/*.pkl`), `.venv/`, and local backups (`archive/`) are excluded via `.gitignore`.

## Run Locally (Windows PowerShell)

```powershell
cd c:\Users\KAVIN\Documents\Coding\Python\factory_doctor_round1
.\.venv\Scripts\streamlit.exe run app.py --server.port 8502
```

First-time environment setup (if `.venv` does not exist yet):

```powershell
uv venv --python 3.15
uv pip install --python .\.venv\Scripts\python.exe --only-binary=:all: -r requirements.txt
```

To rebuild `models/` from `experiments/cache/F_train.pkl`:

```powershell
.\.venv\Scripts\python.exe train_bundle.py
```
