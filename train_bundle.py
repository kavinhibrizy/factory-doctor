"""Train and export the Factory Doctor 50/50 LightGBM + XGBoost ensemble bundle.

1. Runs 5-fold StratifiedKFold CV (seed=2026), fitting the 8 healthy Ridge
   baseline models strictly inside each fold (on training-fold healthy rows only).
2. Computes exact OOF macro-F1 (raw vs tuned class offsets W), per-class
   precision/recall/F1, and 5x5 confusion matrix.
3. Refits Ridge baselines + LightGBM + XGBoost on 100% of training data and
   saves artifacts to models/ for lean, PyTorch-free Streamlit inference.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

import fd_core

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SUB_DIR = BASE_DIR / "submissions"
MODEL_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "experiments" / "cache"

OFFSETS_V5 = np.array([0.65, -0.65, -0.55, 0.15, -0.45], dtype=np.float64)
N_THREADS = min(os.cpu_count() or 4, 12)


def _lgb_params(seed: int) -> dict:
    return dict(
        objective="multiclass",
        num_class=len(fd_core.CLASSES),
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=30,
        feature_fraction=0.3,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=3,
        verbose=-1,
        num_threads=N_THREADS,
        seed=seed,
    )


def _xgb_model(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.4,
        reg_lambda=3,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=N_THREADS,
        random_state=seed,
    )


def main() -> None:
    t0 = time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train_machines.csv")
    F_tr = pd.read_pickle(CACHE_DIR / "F_train.pkl").astype(np.float32)
    classes = list(fd_core.CLASSES)
    assert sorted(train_df["label"].unique()) == classes, f"Unexpected labels: {sorted(train_df['label'].unique())}"

    y = np.searchsorted(np.array(classes), train_df["label"].values)
    healthy = (train_df["label"].values == "healthy")
    print(f"Loaded F_train {F_tr.shape} | threads={N_THREADS}", flush=True)

    # 5-fold CV matching IMPROVEMENTS.md
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    oof_lgb = np.zeros((len(train_df), len(classes)), dtype=np.float64)
    oof_xgb = np.zeros((len(train_df), len(classes)), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(F_tr, y)):
        tf = time.perf_counter()
        ridges_f = fd_core.fit_healthy_ridges(F_tr.iloc[tr_idx].reset_index(drop=True), healthy[tr_idx])
        G_tr = fd_core.apply_healthy_ridges(F_tr.iloc[tr_idx], ridges_f).astype(np.float32)
        G_va = fd_core.apply_healthy_ridges(F_tr.iloc[va_idx], ridges_f).astype(np.float32)

        m_lgb = lgb.train(_lgb_params(seed=1 + fold), lgb.Dataset(G_tr, y[tr_idx]), num_boost_round=700)
        oof_lgb[va_idx] = m_lgb.predict(G_va)

        m_xgb = _xgb_model(seed=2 + fold)
        m_xgb.fit(G_tr, y[tr_idx])
        oof_xgb[va_idx] = m_xgb.predict_proba(G_va)

        p_fold = 0.5 * (oof_lgb[va_idx] + oof_xgb[va_idx])
        f1_fold = f1_score(y[va_idx], p_fold.argmax(axis=1), average="macro")
        print(f"Fold {fold + 1}/5 done in {time.perf_counter() - tf:.1f}s | ens raw macro-F1 = {f1_fold:.5f}", flush=True)

    oof_ens = 0.5 * (oof_lgb + oof_xgb)
    pred_lgb_raw = oof_lgb.argmax(axis=1)
    pred_xgb_raw = oof_xgb.argmax(axis=1)
    pred_ens_raw = oof_ens.argmax(axis=1)
    pred_ens_off = (np.log(oof_ens + 1e-9) + OFFSETS_V5).argmax(axis=1)

    metrics = {
        "n_train": int(len(train_df)),
        "n_features": int(F_tr.shape[1] + 8),
        "n_folds": 5,
        "seed": 2026,
        "lgb_raw_f1": float(f1_score(y, pred_lgb_raw, average="macro")),
        "xgb_raw_f1": float(f1_score(y, pred_xgb_raw, average="macro")),
        "ens_raw_f1": float(f1_score(y, pred_ens_raw, average="macro")),
        "ens_off_f1": float(f1_score(y, pred_ens_off, average="macro")),
        "lgb_off_f1": float(f1_score(y, (np.log(oof_lgb + 1e-9) + OFFSETS_V5).argmax(axis=1), average="macro")),
        "xgb_off_f1": float(f1_score(y, (np.log(oof_xgb + 1e-9) + OFFSETS_V5).argmax(axis=1), average="macro")),
        "per_class_raw": {},
        "per_class_off": {},
    }
    rep_raw = classification_report(y, pred_ens_raw, target_names=classes, output_dict=True, zero_division=0)
    rep_off = classification_report(y, pred_ens_off, target_names=classes, output_dict=True, zero_division=0)
    for c in classes:
        metrics["per_class_raw"][c] = {
            "precision": float(rep_raw[c]["precision"]),
            "recall": float(rep_raw[c]["recall"]),
            "f1": float(rep_raw[c]["f1-score"]),
            "support": int(rep_raw[c]["support"]),
        }
        metrics["per_class_off"][c] = {
            "precision": float(rep_off[c]["precision"]),
            "recall": float(rep_off[c]["recall"]),
            "f1": float(rep_off[c]["f1-score"]),
            "support": int(rep_off[c]["support"]),
        }

    cm_off = confusion_matrix(y, pred_ens_off)
    cm_raw = confusion_matrix(y, pred_ens_raw)
    metrics["confusion_raw"] = cm_raw.tolist()

    print(
        f"\nOOF macro-F1 -> LGB raw: {metrics['lgb_raw_f1']:.5f} | "
        f"XGB raw: {metrics['xgb_raw_f1']:.5f} | "
        f"ENS raw: {metrics['ens_raw_f1']:.5f} | "
        f"ENS + W: {metrics['ens_off_f1']:.5f}",
        flush=True,
    )

    # Full-data refit for production HMI
    t_full = time.perf_counter()
    ridges_full = fd_core.fit_healthy_ridges(F_tr, healthy)
    G_full = fd_core.apply_healthy_ridges(F_tr, ridges_full).astype(np.float32)
    features = list(G_full.columns)

    full_lgb = lgb.train(_lgb_params(seed=1), lgb.Dataset(G_full, y), num_boost_round=700)
    full_xgb = _xgb_model(seed=2)
    full_xgb.fit(G_full, y)
    print(f"Full refit done in {time.perf_counter() - t_full:.1f}s ({len(features)} features)", flush=True)

    # Top feature importance (gain) from full LightGBM
    gains = full_lgb.feature_importance(importance_type="gain")
    order = np.argsort(gains)[::-1][:20]
    feat_imp = [
        {"feature": features[i], "gain": float(gains[i]), "gain_pct": float(100.0 * gains[i] / (gains.sum() + 1e-12))}
        for i in order
    ]

    full_lgb.save_model(str(MODEL_DIR / "lgb_v5.txt"))
    full_xgb.save_model(str(MODEL_DIR / "xgb_v5.json"))
    joblib.dump(
        {
            "ridges": ridges_full,
            "features": features,
            "classes": classes,
            "offsets": OFFSETS_V5,
            "cv_metrics": metrics,
            "confusion": cm_off,
            "feature_importance": feat_imp,
        },
        MODEL_DIR / "bundle_meta.joblib",
        compress=3,
    )
    print(f"Saved bundle to {MODEL_DIR} | total elapsed {time.perf_counter() - t0:.1f}s", flush=True)

    # Sanity check against F_test.pkl and submission_v6_improved.csv if present
    f_test_path = CACHE_DIR / "F_test.pkl"
    sub_path = SUB_DIR / "submission_v6_improved.csv"
    if f_test_path.exists():
        bundle = fd_core.load_bundle(MODEL_DIR)
        F_te = pd.read_pickle(f_test_path).astype(np.float32)
        G_te = fd_core.apply_healthy_ridges(F_te, bundle["ridges"]).astype(np.float32)
        out = fd_core.predict_from_642(G_te, bundle, use_offsets=True)
        dist = pd.Series(out["pred_label"]).value_counts().to_dict()
        print("Test set distribution (bundle + W):", dist, flush=True)
        if sub_path.exists():
            sub_ref = pd.read_csv(sub_path)["label"].values
            agree = float(np.mean(np.array(out["pred_label"]) == sub_ref))
            print(f"Agreement vs submission_v6_improved.csv: {agree * 100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
