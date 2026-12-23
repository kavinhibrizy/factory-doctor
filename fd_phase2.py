"""Phase 2 Industrial Condition Intelligence calculations for Factory Doctor.

All calculations use actual model outputs, actual 642-feature values, exact native
TreeSHAP contributions, actual Ridge healthy baselines from fd_core.py, and verified
5-fold out-of-fold validation predictions. No fabricated values or causal claims.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

import fd_core

# Transparent, documented heuristic severity weights (0 = nominal, higher = greater fault penalty).
# These are engineering demonstration rules — NOT calibrated failure probabilities or RUL estimates.
SEVERITY_PENALTY: dict[str, float] = {
    "healthy": 0.0,
    "imbalance": 28.0,
    "misalignment": 32.0,
    "looseness": 44.0,
    "bearing_fault": 48.0,
}

# Max points deducted per indicator category (total possible penalty = 48 + 40 + 12 = 100 pts).
SIGNAL_IND_MAX_PTS = 10.0
SIGNAL_IND_SPECS: list[tuple[str, str]] = [
    ("log_rms", "Log RMS"),
    ("crest", "Crest Factor"),
    ("kurt", "Kurtosis"),
    ("e450_kurt", "Envelope Kurtosis (450–950 Hz)"),
]
EXCESS_MAX_PTS = 12.0

EXCESS_META: dict[str, str] = {
    "excess_x1a": "1X · metadata + floors + peer (2X, 3X)",
    "excess_x1b": "1X · metadata + floors only",
    "excess_x2a": "2X · metadata + floors + peer (1X, 3X)",
    "excess_x2b": "2X · metadata + floors only",
    "excess_x3a": "3X · metadata + floors + peer (1X, 2X)",
    "excess_x3b": "3X · metadata + floors only",
    "excess_x1_from2": "1X · metadata + floors + 2X only",
    "excess_x2_from1": "2X · metadata + floors + 1X only",
}

SEVERE_FAULT_CLASSES = ("bearing_fault", "looseness")

HEALTH_DISCLAIMER = "Heuristic Condition Index — Not a validated RUL estimate"
PRIORITY_DISCLAIMER = (
    "Rule-based screening priority on a single 1.0 s window — actual maintenance decisions "
    "require physical engineering inspection and operational context."
)
EXPLAIN_DISCLAIMER = (
    "Native exact TreeSHAP margin contributions for this single machine — not causal physical proof. "
    "LightGBM and XGBoost use different margin scales and are reported separately."
)
OFFSET_DISCLAIMER = (
    "Probability-space log-odds shift applied after 50/50 probability averaging "
    "(not logits-before-softmax and not probability calibration)."
)


def feature_family(name: str) -> str:
    """Categorize a 642-pipeline feature name into a consistent signal family."""
    if name.startswith("excess_"):
        return "Healthy Ridge Excess"
    if (
        "env_" in name
        or name.startswith(("e250_", "e350_", "e450_", "e650_", "burst_", "b_env_", "b_bp_"))
    ):
        return "Envelope & Bearing"
    if any(
        tok in name
        for tok in ("ls", "ord_", "o1", "o2", "o3", "harm", "half", "ratio", "n_int", "n_half", "r2_", "r3_", "r0.5")
    ):
        return "Orders & Harmonics"
    return "Time / Spectral / Other"


def compute_healthy_reference(
    F_train: pd.DataFrame,
    train_df: pd.DataFrame,
    ridges: dict[str, Any],
) -> dict[str, Any]:
    """Compute empirical healthy-class quantiles from actual training data (label == 'healthy')."""
    h_mask = train_df["label"].values == "healthy"
    G_h = fd_core.apply_healthy_ridges(F_train.loc[h_mask].reset_index(drop=True), ridges)

    stats_map: dict[str, dict[str, float]] = {}
    for col, _ in SIGNAL_IND_SPECS:
        vals = np.asarray(G_h[col].values, dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        stats_map[col] = {
            "p50": float(np.quantile(vals, 0.50)),
            "p90": float(np.quantile(vals, 0.90)),
            "p95": float(np.quantile(vals, 0.95)),
            "p99": float(np.quantile(vals, 0.99)),
            "p995": float(np.quantile(vals, 0.995)),
        }

    ex_abs = np.max(
        np.abs(G_h[["excess_x1b", "excess_x2b", "excess_x3b"]].values.astype(np.float64)),
        axis=1,
    )
    ex_abs = ex_abs[np.isfinite(ex_abs)]
    stats_map["max_abs_excess_b"] = {
        "p50": float(np.quantile(ex_abs, 0.50)),
        "p90": float(np.quantile(ex_abs, 0.90)),
        "p95": float(np.quantile(ex_abs, 0.95)),
        "p99": float(np.quantile(ex_abs, 0.99)),
        "p995": float(np.quantile(ex_abs, 0.995)),
    }
    return {"n_healthy": int(h_mask.sum()), "quantiles": stats_map}


def compute_health_index(
    p_ens: np.ndarray,
    classes: list[str],
    feat_row: pd.Series | dict[str, Any],
    healthy_ref: dict[str, Any],
) -> dict[str, Any]:
    """Compute a transparent, itemized heuristic Machine Health Index (0–100)."""
    p = np.asarray(p_ens, dtype=np.float64).reshape(-1)
    qmap = healthy_ref["quantiles"]

    # 1. Fault severity component (weighted by ensemble probabilities, max 48 pts)
    fault_penalty = float(sum(p[i] * SEVERITY_PENALTY.get(c, 30.0) for i, c in enumerate(classes)))

    # 2. Signal indicator deviation beyond healthy P90..P99.5 (4 indicators × 10 pts = max 40 pts)
    ind_rows: list[dict[str, Any]] = []
    signal_penalty = 0.0
    n_above_p99 = 0
    for col, label in SIGNAL_IND_SPECS:
        val = float(feat_row[col])
        q = qmap[col]
        denom = max(q["p995"] - q["p90"], 1e-6)
        frac = float(np.clip((val - q["p90"]) / denom, 0.0, 1.0)) if np.isfinite(val) else 0.0
        pen = frac * SIGNAL_IND_MAX_PTS
        signal_penalty += pen
        above_p99 = bool(np.isfinite(val) and val > q["p99"])
        if above_p99:
            n_above_p99 += 1
        ind_rows.append(
            {
                "indicator": label,
                "feature": col,
                "value": val,
                "healthy_p50": q["p50"],
                "healthy_p90": q["p90"],
                "healthy_p99": q["p99"],
                "healthy_p995": q["p995"],
                "above_p99": above_p99,
                "penalty": pen,
                "max_penalty": SIGNAL_IND_MAX_PTS,
            }
        )

    # 3. Harmonic excess deviation (max |excess_x1b, x2b, x3b| beyond healthy P90..P99.5, max 12 pts)
    ex_val = float(
        max(
            abs(float(feat_row["excess_x1b"])),
            abs(float(feat_row["excess_x2b"])),
            abs(float(feat_row["excess_x3b"])),
        )
    )
    qe = qmap["max_abs_excess_b"]
    ex_frac = float(np.clip((ex_val - qe["p90"]) / max(qe["p995"] - qe["p90"], 1e-6), 0.0, 1.0))
    excess_penalty = ex_frac * EXCESS_MAX_PTS
    ex_above_p99 = bool(ex_val > qe["p99"])

    total_penalty = float(np.clip(fault_penalty + signal_penalty + excess_penalty, 0.0, 100.0))
    score = float(round(100.0 - total_penalty, 1))

    if score >= 80.0:
        band = "Healthy Band"
    elif score >= 55.0:
        band = "Watch Band"
    else:
        band = "Inspection Band"

    return {
        "score": score,
        "band": band,
        "fault_penalty": fault_penalty,
        "signal_penalty": signal_penalty,
        "excess_penalty": excess_penalty,
        "total_penalty": total_penalty,
        "indicators": ind_rows,
        "max_abs_excess_b": ex_val,
        "excess_p90": qe["p90"],
        "excess_p99": qe["p99"],
        "excess_p995": qe["p995"],
        "excess_above_p99": ex_above_p99,
        "n_above_p99": n_above_p99,
        "n_healthy_ref": int(healthy_ref["n_healthy"]),
        "disclaimer": HEALTH_DISCLAIMER,
    }


def compute_maintenance_priority(
    health: dict[str, Any],
    p_ens: np.ndarray,
    classes: list[str],
    *,
    high_cutoff: float = 55.0,
    med_cutoff: float = 80.0,
    severe_prob_cutoff: float = 0.70,
    p99_trigger_count: int = 2,
) -> dict[str, Any]:
    """Map Condition Index + verified indicator flags to Low / Medium / High priority."""
    p = np.asarray(p_ens, dtype=np.float64).reshape(-1)
    prob_map = {c: float(p[i]) for i, c in enumerate(classes)}
    severe_prob = float(sum(prob_map.get(c, 0.0) for c in SEVERE_FAULT_CLASSES))
    score = float(health["score"])
    n_p99 = int(health["n_above_p99"])
    ex_p99 = bool(health["excess_above_p99"])

    reasons: list[str] = []
    high_hits = 0
    med_hits = 0

    if score < high_cutoff:
        reasons.append(f"Condition Index {score:.1f} < {high_cutoff:.0f} (High threshold)")
        high_hits += 1
    elif score < med_cutoff:
        reasons.append(f"Condition Index {score:.1f} < {med_cutoff:.0f} (Medium threshold)")
        med_hits += 1

    if severe_prob >= severe_prob_cutoff:
        reasons.append(
            f"Combined severe-fault prob (bearing + looseness) = {severe_prob * 100:.1f}% ≥ {severe_prob_cutoff * 100:.0f}%"
        )
        high_hits += 1

    if n_p99 >= p99_trigger_count:
        reasons.append(f"{n_p99} signal indicator(s) exceed healthy P99 (trigger ≥ {p99_trigger_count})")
        med_hits += 1

    if ex_p99:
        reasons.append(f"Max |excess_x*b| ({health['max_abs_excess_b']:.3f}) exceeds healthy P99 ({health['excess_p99']:.3f})")
        med_hits += 1

    if high_hits > 0:
        priority = "High"
    elif med_hits > 0:
        priority = "Medium"
    else:
        priority = "Low"
        reasons.append(
            f"Condition Index {score:.1f} ≥ {med_cutoff:.0f}; no severe-fault or P99 rule triggered"
        )

    return {
        "priority": priority,
        "reasons": reasons,
        "severe_prob": severe_prob,
        "thresholds": {
            "high_cutoff": float(high_cutoff),
            "med_cutoff": float(med_cutoff),
            "severe_prob_cutoff": float(severe_prob_cutoff),
            "p99_trigger_count": int(p99_trigger_count),
        },
        "disclaimer": PRIORITY_DISCLAIMER,
    }


def explain_single_prediction(
    G_row: pd.DataFrame,
    bundle: dict[str, Any],
    target_class: str | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Compute exact native TreeSHAP contributions separately for LightGBM and XGBoost."""
    features: list[str] = list(bundle["features"])
    classes: list[str] = list(bundle["classes"])
    n_f = len(features)
    n_c = len(classes)

    X = G_row[features].astype(np.float32).iloc[[0]]
    x_vals = X.iloc[0].values.astype(np.float64)

    p_pred = fd_core.predict_from_642(G_row.iloc[[0]], bundle, use_offsets=True)
    if target_class is None or target_class not in classes:
        target_class = str(p_pred["pred_label"][0])
    c_idx = classes.index(target_class)

    # LightGBM exact TreeSHAP: shape (1, n_classes * (n_features + 1))
    lgb_raw = np.asarray(bundle["lgb"].predict(X, raw_score=True), dtype=np.float64).reshape(-1)
    lgb_c_all = np.asarray(bundle["lgb"].predict(X, pred_contrib=True), dtype=np.float64).reshape(n_c, n_f + 1)
    lgb_phi = lgb_c_all[c_idx, :n_f]
    lgb_bias = float(lgb_c_all[c_idx, n_f])
    lgb_err = float(abs((lgb_phi.sum() + lgb_bias) - lgb_raw[c_idx]))

    # XGBoost exact TreeSHAP: shape (1, n_classes, n_features + 1)
    dm = xgb.DMatrix(X)
    xgb_booster = bundle["xgb"].get_booster()
    xgb_raw = np.asarray(xgb_booster.predict(dm, output_margin=True), dtype=np.float64).reshape(-1)
    xgb_c_all = np.asarray(xgb_booster.predict(dm, pred_contribs=True), dtype=np.float64)[0]
    xgb_phi = xgb_c_all[c_idx, :n_f]
    xgb_bias = float(xgb_c_all[c_idx, n_f])
    xgb_err = float(abs((xgb_phi.sum() + xgb_bias) - xgb_raw[c_idx]))

    def _top_df(phi: np.ndarray) -> pd.DataFrame:
        order = np.argsort(-np.abs(phi))[:top_k]
        rows = []
        for idx in order:
            fn = features[int(idx)]
            val = float(x_vals[int(idx)])
            rows.append(
                {
                    "feature": fn,
                    "family": feature_family(fn),
                    "value": val,
                    "contribution": float(phi[int(idx)]),
                    "direction": "Toward class" if phi[int(idx)] >= 0 else "Against class",
                }
            )
        return pd.DataFrame(rows)

    return {
        "target_class": target_class,
        "lgb": {
            "base_value": lgb_bias,
            "margin_sum": float(lgb_phi.sum() + lgb_bias),
            "raw_score": float(lgb_raw[c_idx]),
            "additivity_error": lgb_err,
            "top": _top_df(lgb_phi),
        },
        "xgb": {
            "base_value": xgb_bias,
            "margin_sum": float(xgb_phi.sum() + xgb_bias),
            "raw_score": float(xgb_raw[c_idx]),
            "additivity_error": xgb_err,
            "top": _top_df(xgb_phi),
        },
        "disclaimer": EXPLAIN_DISCLAIMER,
    }


def compute_excess_breakdown(F_row: pd.DataFrame, ridges: dict[str, Any]) -> pd.DataFrame:
    """Compute exact observed, Ridge expected healthy baseline, and excess residual for all 8 features."""
    F1 = F_row.iloc[[0]].reset_index(drop=True)
    rows = []
    for feat_name, (col, extra, model) in ridges.items():
        Z = fd_core.design_healthy_matrix(F1, extra)
        obs = float(F1[col].values[0])
        exp = float(model.predict(Z)[0])
        exc = obs - exp
        rows.append(
            {
                "feature": feat_name,
                "harmonic": col.replace("ls", "").replace("_log", "") + "X",
                "target_col": col,
                "conditioning": EXCESS_META.get(feat_name, ", ".join(extra) or "metadata + floors"),
                "observed": obs,
                "expected_healthy": exp,
                "excess": exc,
            }
        )
    return pd.DataFrame(rows)


def compute_w_offset_analysis(
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Exact probability-space log-odds offset decomposition matching fd_core.py:617–619."""
    classes = list(bundle["classes"])
    offsets = np.asarray(bundle["offsets"], dtype=np.float64)
    pl = np.asarray(p_lgb, dtype=np.float64).reshape(-1)
    px = np.asarray(p_xgb, dtype=np.float64).reshape(-1)
    p_ens = 0.5 * (pl + px)
    raw_log = np.log(p_ens + 1e-9)
    adj_score = raw_log + offsets

    raw_idx = int(raw_log.argmax())
    off_idx = int(adj_score.argmax())
    raw_rank = pd.Series(-raw_log).rank(method="min").astype(int).values
    off_rank = pd.Series(-adj_score).rank(method="min").astype(int).values

    rows = []
    for i, c in enumerate(classes):
        rows.append(
            {
                "class": c,
                "display": fd_core.CLASS_DISPLAY[c],
                "p_lgb": float(pl[i]),
                "p_xgb": float(px[i]),
                "p_ens": float(p_ens[i]),
                "log_p_ens": float(raw_log[i]),
                "w_offset": float(offsets[i]),
                "adjusted_score": float(adj_score[i]),
                "rank_raw": int(raw_rank[i]),
                "rank_off": int(off_rank[i]),
            }
        )
    return {
        "pred_raw": classes[raw_idx],
        "pred_off": classes[off_idx],
        "changed": bool(raw_idx != off_idx),
        "table": pd.DataFrame(rows),
        "disclaimer": OFFSET_DISCLAIMER,
    }


def compute_oof_failure_analysis(
    oof_data: dict[str, Any],
    train_df: pd.DataFrame,
    F_train: pd.DataFrame,
    ridges: dict[str, Any],
) -> dict[str, Any]:
    """Subgroup error analysis using verified 5-fold OOF predictions and real metadata/features."""
    classes = [str(c) for c in oof_data["classes"]]
    y_true_idx = np.asarray(oof_data["y"], dtype=int)
    p_ens = np.asarray(oof_data["oof_ens"], dtype=np.float64)
    offsets = np.asarray(oof_data["offsets"], dtype=np.float64)

    pred_raw_idx = p_ens.argmax(axis=1)
    pred_off_idx = (np.log(p_ens + 1e-9) + offsets).argmax(axis=1)

    df = train_df.copy().reset_index(drop=True)
    df["y_true"] = [classes[i] for i in y_true_idx]
    df["y_pred_raw"] = [classes[i] for i in pred_raw_idx]
    df["y_pred_off"] = [classes[i] for i in pred_off_idx]
    df["correct_raw"] = df["y_true"] == df["y_pred_raw"]
    df["correct_off"] = df["y_true"] == df["y_pred_off"]
    df["rpm_bin"] = pd.cut(df["rpm"], bins=[0, 1200, 1600, 2000, 5000], labels=["≤1200", "1201–1600", "1601–2000", ">2000"])
    df["load_bin"] = pd.cut(df["load_pct"], bins=[0, 45, 70, 105], labels=["≤45%", "46–70%", ">70%"])

    # Attach key real features (using exact fold-free descriptive features + full-ridge excess only for illustration,
    # while labeling excess as descriptive from production ridge OR recomputing exact features from F_train).
    G_desc = fd_core.apply_healthy_ridges(F_train.reset_index(drop=True), ridges)
    for col in ("ls1.0_log", "ls2.0_log", "ls3.0_log", "log_rms", "crest", "kurt", "e450_kurt", "e450_env_bpfo_score", "e450_env_bpfi_score", "excess_x1a", "excess_x1b"):
        if col in G_desc.columns:
            df[col] = G_desc[col].values

    def _subgroup_table(group_col: str) -> pd.DataFrame:
        grp = df.groupby(group_col, observed=False)
        out = grp.agg(
            total=("y_true", "size"),
            errors_raw=("correct_raw", lambda s: int((~s).sum())),
            errors_off=("correct_off", lambda s: int((~s).sum())),
            acc_raw=("correct_raw", "mean"),
            acc_off=("correct_off", "mean"),
        ).reset_index()
        out["err_rate_off_pct"] = 100.0 * (1.0 - out["acc_off"])
        return out

    # Recall heatmap tables (with W offsets, matching live default)
    heat_mount = (
        df.groupby(["y_true", "sensor_mount"], observed=False)["correct_off"]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(columns={"sum": "correct", "mean": "recall"})
    )
    heat_mtype = (
        df.groupby(["y_true", "machine_type"], observed=False)["correct_off"]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(columns={"sum": "correct", "mean": "recall"})
    )

    # --- Deep dive 1: Imbalance -> Healthy (with W) ---
    imb = df[df["y_true"] == "imbalance"]
    imb_hit = imb[imb["y_pred_off"] == "imbalance"]
    imb_miss_h = imb[imb["y_pred_off"] == "healthy"]
    imb_feats = ["ls1.0_log", "excess_x1b", "excess_x1a", "rpm", "load_pct", "log_rms", "crest"]
    imb_cmp = pd.DataFrame(
        [
            {
                "metric": f,
                "missed_as_healthy_med": float(imb_miss_h[f].median()) if len(imb_miss_h) else np.nan,
                "detected_med": float(imb_hit[f].median()) if len(imb_hit) else np.nan,
                "delta": float(imb_miss_h[f].median() - imb_hit[f].median()) if len(imb_miss_h) else np.nan,
            }
            for f in imb_feats
        ]
    )
    imb_by_mount = (
        imb.groupby("sensor_mount", observed=False)
        .agg(total=("y_true", "size"), to_healthy=("y_pred_off", lambda s: int((s == "healthy").sum())))
        .reset_index()
    )
    imb_by_mount["rate_pct"] = 100.0 * imb_by_mount["to_healthy"] / imb_by_mount["total"].clip(lower=1)

    # --- Deep dive 2: Bearing Fault -> Healthy (Motor Base vs Bearing Housing) ---
    brg = df[df["y_true"] == "bearing_fault"]
    brg_by_mount = (
        brg.groupby("sensor_mount", observed=False)
        .agg(
            total=("y_true", "size"),
            detected=("correct_off", "sum"),
            to_healthy=("y_pred_off", lambda s: int((s == "healthy").sum())),
            recall=("correct_off", "mean"),
        )
        .reset_index()
    )
    brg_by_mount["to_healthy_pct"] = 100.0 * brg_by_mount["to_healthy"] / brg_by_mount["total"].clip(lower=1)

    # Controlled breakdown by machine_type × sensor_mount & bearing_model × sensor_mount
    brg_ctrl_mt = (
        brg.groupby(["machine_type", "sensor_mount"], observed=False)
        .agg(
            total=("y_true", "size"),
            to_healthy=("y_pred_off", lambda s: int((s == "healthy").sum())),
            recall=("correct_off", "mean"),
        )
        .reset_index()
    )
    brg_ctrl_brg = (
        brg.groupby(["bearing_model", "sensor_mount"], observed=False)
        .agg(
            total=("y_true", "size"),
            to_healthy=("y_pred_off", lambda s: int((s == "healthy").sum())),
            recall=("correct_off", "mean"),
        )
        .reset_index()
    )

    brg_mb_miss = brg[(brg["sensor_mount"] == "motor_base") & (brg["y_pred_off"] == "healthy")]
    brg_mb_hit = brg[(brg["sensor_mount"] == "motor_base") & (brg["y_pred_off"] == "bearing_fault")]
    brg_feats = ["e450_kurt", "e450_env_bpfo_score", "e450_env_bpfi_score", "crest", "kurt", "log_rms", "load_pct", "rpm"]
    brg_feats = [f for f in brg_feats if f in brg.columns]
    brg_cmp = pd.DataFrame(
        [
            {
                "metric": f,
                "mb_missed_as_healthy_med": float(brg_mb_miss[f].median()) if len(brg_mb_miss) else np.nan,
                "mb_detected_med": float(brg_mb_hit[f].median()) if len(brg_mb_hit) else np.nan,
                "delta": float(brg_mb_miss[f].median() - brg_mb_hit[f].median()) if len(brg_mb_miss) else np.nan,
            }
            for f in brg_feats
        ]
    )

    # Validation transparency metadata audit
    dup_ids = int(train_df["id"].duplicated().sum()) if "id" in train_df.columns else 0
    meta_cols_chk = [c for c in ("machine_type", "bearing_model", "rpm", "load_pct", "age_years", "temperature_c") if c in train_df.columns]
    dup_meta = int(train_df.duplicated(meta_cols_chk).sum()) if meta_cols_chk else 0

    return {
        "n_total": int(len(df)),
        "n_errors_raw": int((~df["correct_raw"]).sum()),
        "n_errors_off": int((~df["correct_off"]).sum()),
        "by_mount": _subgroup_table("sensor_mount"),
        "by_mtype": _subgroup_table("machine_type"),
        "by_bearing": _subgroup_table("bearing_model"),
        "by_rpm": _subgroup_table("rpm_bin"),
        "by_load": _subgroup_table("load_bin"),
        "heat_mount": heat_mount,
        "heat_mtype": heat_mtype,
        "imbalance": {
            "total": int(len(imb)),
            "to_healthy_raw": int((imb["y_pred_raw"] == "healthy").sum()),
            "to_healthy_off": int(len(imb_miss_h)),
            "comparison": imb_cmp,
            "by_mount": imb_by_mount,
        },
        "bearing": {
            "total": int(len(brg)),
            "to_healthy_raw": int((brg["y_pred_raw"] == "healthy").sum()),
            "to_healthy_off": int((brg["y_pred_off"] == "healthy").sum()),
            "by_mount": brg_by_mount,
            "ctrl_machine_type": brg_ctrl_mt,
            "ctrl_bearing_model": brg_ctrl_brg,
            "mb_comparison": brg_cmp,
            "mb_to_healthy_off": int(len(brg_mb_miss)),
        },
        "audit": {
            "duplicate_ids": dup_ids,
            "duplicate_meta_tuples": dup_meta,
            "has_physical_machine_id": "machine_id" in train_df.columns or "asset_id" in train_df.columns,
            "has_session_id": "session_id" in train_df.columns,
            "ridge_fit_in_fold": True,
        },
    }
