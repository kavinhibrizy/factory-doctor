"""Factory Doctor — Predictive Maintenance Vibration HMI (Streamlit).

Clean, light industrial HMI console powered by the 642-feature physics pipeline
and a PyTorch-free 50/50 LightGBM + XGBoost ensemble trained in train_bundle.py.
"""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import fd_core
import fd_data_provider
import fd_inference
import fd_phase2
import fd_phase3

BASE_DIR = fd_inference.BASE_DIR
DATA_DIR = fd_inference.DATA_DIR
MODEL_DIR = fd_inference.MODEL_DIR
CACHE_DIR = fd_inference.CACHE_DIR
OOF_CACHE_PATH = CACHE_DIR / "oof_v5_predictions.npz"
MAX_UPLOAD_BYTES = fd_inference.MAX_UPLOAD_BYTES

# ---------------------------------------------------------------------------
# Palette & concise industrial copy
# ---------------------------------------------------------------------------
INK = "#0F172A"
SLATE = "#16202E"
MUTED = "#475569"
SUBTLE = "#64748B"
BORDER = "#D5DCE4"
FLOOR = "#EDF1F5"
PANEL = "#FFFFFF"
ACCENT = "#C2410C"

FAULT_ORDER = ["healthy", "imbalance", "misalignment", "bearing_fault", "looseness"]

FAULT_SHORT = {
    "healthy": "Healthy",
    "imbalance": "Imbalance",
    "misalignment": "Misalignment",
    "bearing_fault": "Bearing",
    "looseness": "Looseness",
}

CM_SHORT = {
    "healthy": "Healthy",
    "imbalance": "Imbalance",
    "misalignment": "Misalign",
    "bearing_fault": "Bearing",
    "looseness": "Looseness",
}

MACHINE_UI = {
    "Pump": "pump",
    "Fan": "fan",
    "Compressor": "compressor",
    "Conveyor": "conveyor_motor",
}
MACHINE_UI_REV = {v: k for k, v in MACHINE_UI.items()}

MOUNT_UI = {
    "Housing": "bearing_housing",
    "Base": "motor_base",
}
MOUNT_UI_REV = {v: k for k, v in MOUNT_UI.items()}

FAULT_CUE = {
    "healthy": "Balanced shaft orders within load-adjusted baseline.",
    "imbalance": "Elevated 1X harmonic — consistent with possible mass unbalance.",
    "misalignment": "Elevated 2X/3X harmonics — consistent with shaft or coupling offset.",
    "bearing_fault": "Elevated envelope impulsiveness — consistent with bearing-related abnormality.",
    "looseness": "Broad harmonic energy with crest elevation — consistent with structural looseness.",
}

FAULT_ACTION = {
    "healthy": "Continue routine vibration monitoring",
    "imbalance": "Verify rotor balance during scheduled inspection",
    "misalignment": "Inspect coupling alignment; requires physical verification",
    "bearing_fault": "Inspect bearing assembly & lubrication; requires physical inspection",
    "looseness": "Check baseplate & anchor bolt torque; requires physical inspection",
}

STATUS_MAP = {
    "healthy": ("NOMINAL", "#059669", "#ECFDF5", "#A7F3D0"),
    "imbalance": ("ADVISORY", "#B45309", "#FFFBEB", "#FDE68A"),
    "misalignment": ("ADVISORY", "#B45309", "#FFFBEB", "#FDE68A"),
    "bearing_fault": ("ALERT", "#B91C1C", "#FEF2F2", "#FECACA"),
    "looseness": ("ALERT", "#B91C1C", "#FEF2F2", "#FECACA"),
}

COMPONENT_TAG = {
    "pump": ("PMP-01", "Centrifugal Pump"),
    "fan": ("FAN-01", "Industrial Fan"),
    "compressor": ("CMP-01", "Air Compressor"),
    "conveyor_motor": ("CNV-01", "Conveyor Drive"),
}


def monitoring_status(pred_label: str, lang: str = "en") -> tuple[str, str, str, str]:
    """Return (localized_label, fg_hex, bg_hex, border_hex) for a predicted fault class."""
    raw_lbl, fg, bg, bd = STATUS_MAP.get(pred_label, ("MONITOR", "#475569", "#F8FAFC", "#CBD5E1"))
    loc_key = {"NOMINAL": "status_nominal", "ADVISORY": "status_advisory", "ALERT": "status_alert"}.get(raw_lbl)
    return (fd_phase3.t(loc_key, lang) if loc_key else raw_lbl), fg, bg, bd


def cur_lang() -> str:
    val = st.session_state.get("ui_lang")
    return str(val) if val in ("en", "id") else "en"

st.set_page_config(
    page_title="Factory Doctor · Vibration HMI",
    page_icon="⚙",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# HTML / CSS helpers (CommonMark-safe: strip leading indentation per line)
# ---------------------------------------------------------------------------
def render_html(markup: str) -> None:
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_css() -> None:
    render_html(
        f"""
        <style>
        .stApp {{
            background-color: {FLOOR};
            color: {INK};
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif;
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
            height: 2.2rem;
        }}
        .block-container {{
            padding-top: 2.85rem !important;
            padding-bottom: 1.8rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
            max-width: 1380px;
        }}
        .fd-mono {{
            font-family: 'Cascadia Mono', 'SFMono-Regular', Consolas, monospace;
            font-variant-numeric: tabular-nums;
        }}
        /* Top industrial header */
        .fd-header {{
            background: {SLATE};
            border: 1px solid #0B1220;
            border-radius: 10px;
            padding: 0.78rem 1.2rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.65rem;
            flex-wrap: wrap;
        }}
        .fd-brand {{
            display: flex;
            align-items: center;
            gap: 0.72rem;
        }}
        .fd-title {{
            color: #F8FAFC;
            font-size: 1.06rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            line-height: 1.15;
            margin: 0;
        }}
        .fd-title-row {{
            display: flex;
            align-items: center;
            gap: 0.48rem;
            flex-wrap: wrap;
        }}
        .fd-demo-pill {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.62rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #FDBA74;
            background: rgba(194, 65, 12, 0.22);
            border: 1px solid rgba(253, 186, 116, 0.45);
            border-radius: 4px;
            padding: 0.1rem 0.4rem;
            line-height: 1.25;
        }}
        .fd-subtitle {{
            color: #94A3B8;
            font-size: 0.73rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin: 0.1rem 0 0 0;
        }}
        /* Compact Asset Status Strip (Machine Monitor) */
        .fd-status-strip {{
            background: {PANEL};
            border: 1px solid {BORDER};
            border-radius: 8px;
            padding: 0.48rem 0.85rem;
            margin: 0.05rem 0 0.68rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            flex-wrap: wrap;
        }}
        .fd-status-items {{
            display: flex;
            align-items: center;
            gap: 0.46rem;
            flex-wrap: wrap;
            font-size: 0.72rem;
            color: {INK};
        }}
        .fd-status-tag {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.63rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {SUBTLE};
            text-transform: uppercase;
            white-space: nowrap;
        }}
        .fd-status-val {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-weight: 700;
            color: {INK};
            white-space: nowrap;
        }}
        .fd-status-sep {{
            color: #CBD5E1;
            font-size: 0.76rem;
            user-select: none;
        }}
        .fd-status-pill {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.66rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.14rem 0.5rem;
            border-radius: 4px;
            border: 1px solid transparent;
            white-space: nowrap;
        }}
        .fd-env-pill {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {MUTED};
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-radius: 4px;
            padding: 0.14rem 0.5rem;
            white-space: nowrap;
        }}
        /* Diagnostic Summary 4-column hairline grid */
        .fd-summary-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem 1rem;
            padding: 0.15rem 0 0.3rem 0;
        }}
        .fd-summary-cell {{
            border-left: 2px solid #CBD5E1;
            padding-left: 0.65rem;
            min-width: 0;
        }}
        .fd-summary-main {{
            font-size: 0.84rem;
            font-weight: 700;
            color: {INK};
            line-height: 1.3;
            margin-top: 0.1rem;
        }}
        .fd-summary-sub {{
            font-size: 0.74rem;
            color: {MUTED};
            line-height: 1.35;
            margin-top: 0.14rem;
        }}
        .fd-summary-note {{
            font-size: 0.71rem;
            color: {SUBTLE};
            border-top: 1px solid #E5E9F0;
            padding-top: 0.42rem;
            margin-top: 0.45rem;
            line-height: 1.35;
        }}
        .fd-schema-note {{
            font-size: 0.72rem;
            color: {SUBTLE};
            margin: 0.25rem 0 0.35rem 0;
            line-height: 1.35;
        }}
        @media (max-width: 900px) {{
            .fd-summary-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .fd-kpis {{
            display: flex;
            align-items: center;
            gap: 1.15rem;
            flex-wrap: wrap;
        }}
        .fd-kpi {{
            border-left: 1px solid #2D3B4E;
            padding-left: 0.9rem;
            text-align: right;
        }}
        .fd-kpi-label {{
            color: #94A3B8;
            font-size: 0.65rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            line-height: 1.1;
        }}
        .fd-kpi-val {{
            color: #F1F5F9;
            font-size: 0.9rem;
            font-weight: 700;
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
            line-height: 1.3;
        }}
        .fd-kpi-val.accent {{
            color: #FDBA74;
        }}
        /* Section descriptor */
        .fd-lead {{
            color: {MUTED};
            font-size: 0.84rem;
            margin: 0.15rem 0 0.65rem 0.05rem;
        }}
        /* Clean hairline card title */
        .fd-card-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.48rem;
            margin-bottom: 0.55rem;
            border-bottom: 1px solid #E5E9F0;
            gap: 0.5rem;
        }}
        .fd-card-title {{
            font-size: 0.78rem;
            font-weight: 700;
            color: {INK};
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .fd-chip {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.72rem;
            font-weight: 600;
            color: {MUTED};
            background: #F1F5F9;
            border: 1px solid #DCE3EC;
            border-radius: 5px;
            padding: 0.12rem 0.48rem;
            white-space: nowrap;
        }}
        /* Telemetry 4x2 grid inside left panel (hairline only, zero nested boxes) */
        .fd-spec-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.45rem 0.75rem;
            padding: 0.65rem 0.1rem 0.45rem 0.1rem;
            border-bottom: 1px solid #E5E9F0;
        }}
        .fd-spec-label {{
            font-size: 0.64rem;
            font-weight: 600;
            color: {SUBTLE};
            text-transform: uppercase;
            letter-spacing: 0.05em;
            line-height: 1.2;
        }}
        .fd-spec-val {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.85rem;
            font-weight: 700;
            color: {INK};
            line-height: 1.3;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        /* Signal stat strip */
        .fd-stat-row {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.5rem;
            padding: 0.55rem 0 0.45rem 0;
        }}
        .fd-stat-row.bordered {{
            border-top: 1px solid #E5E9F0;
            margin-top: 0.1rem;
        }}
        .fd-ref-note {{
            font-size: 0.72rem;
            color: {SUBTLE};
            border-top: 1px solid #E5E9F0;
            padding-top: 0.45rem;
            margin-top: 0.25rem;
            line-height: 1.35;
        }}
        .fd-stat-item {{
            text-align: left;
            padding-left: 0.5rem;
            border-left: 2px solid #CBD5E1;
        }}
        .fd-stat-val {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.94rem;
            font-weight: 700;
            color: {INK};
            line-height: 1.2;
        }}
        .fd-stat-delta {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.7rem;
            font-weight: 600;
            line-height: 1.2;
        }}
        /* Diagnosis banner */
        .fd-diag-box {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.62rem 0.85rem;
            border-radius: 7px;
            border: 1px solid #E2E8F0;
            margin-bottom: 0.45rem;
            flex-wrap: wrap;
        }}
        .fd-diag-left {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }}
        .fd-led {{
            width: 11px;
            height: 11px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .fd-diag-name {{
            font-size: 1.06rem;
            font-weight: 800;
            letter-spacing: 0.01em;
            line-height: 1.1;
        }}
        .fd-diag-right {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .fd-conf {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.12rem;
            font-weight: 800;
            color: {INK};
        }}
        .fd-cue {{
            font-size: 0.8rem;
            color: {MUTED};
            margin: 0.05rem 0 0.55rem 0;
            line-height: 1.35;
        }}
        .fd-truth-badge {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.68rem;
            font-weight: 700;
            padding: 0.16rem 0.46rem;
            border-radius: 4px;
            white-space: nowrap;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        /* Bearing freq mini list (pulled tightly under harmonic chart) */
        .fd-freq-list {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.45rem;
            padding: 0.45rem 0 0.05rem 0;
            border-top: 1px solid #E5E9F0;
            margin-top: -1.05rem;
        }}
        .fd-stat-row.lab-tight {{
            border-top: 1px solid #E5E9F0;
            margin-top: -0.95rem;
            padding: 0.52rem 0 0.05rem 0;
        }}
        /* Fleet summary bar */
        .fd-fleet-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.6rem;
            margin: 0.4rem 0 0.7rem 0;
        }}
        .fd-fleet-cell {{
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-top-width: 3px;
            border-radius: 6px;
            padding: 0.48rem 0.7rem;
        }}
        /* Model CV KPI strip */
        .fd-cv-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }}
        .fd-cv-cell {{
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 0.45rem 0.65rem;
        }}
        /* Subtle divider caption */
        .fd-mini-head {{
            font-size: 0.7rem;
            font-weight: 700;
            color: {SUBTLE};
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin: 0.35rem 0 0.2rem 0;
        }}
        /* Equal-height sibling bordered cards (Streamlit 1.69 DOM: stColumn > stVerticalBlock > stLayoutWrapper > stVerticalBlock) */
        div[data-testid="stHorizontalBlock"] {{
            align-items: stretch;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"]:only-child {{
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
            height: 100% !important;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"]:only-child > div[data-testid="stVerticalBlock"] {{
            flex: 1 1 auto !important;
            height: 100% !important;
        }}
        /* Unified neat button sizing & alignment */
        div.stButton > button,
        div.stDownloadButton > button {{
            min-height: 2.3rem;
            border-radius: 6px;
            font-size: 0.81rem;
            font-weight: 600;
            padding: 0.32rem 0.65rem;
            white-space: nowrap;
            border: 1px solid #CBD5E1;
            transition: background-color 0.14s ease, border-color 0.14s ease, color 0.14s ease;
        }}
        div.stButton > button[kind="secondary"] {{
            background-color: #FFFFFF;
            color: {INK};
        }}
        div.stButton > button[kind="secondary"]:hover {{
            border-color: {SLATE};
            background-color: #F8FAFC;
            color: {INK};
        }}
        div.stButton > button[kind="primary"] {{
            background-color: {ACCENT};
            border-color: {ACCENT};
            color: #FFFFFF;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background-color: #9A3412;
            border-color: #9A3412;
        }}
        /* Compact labels above inputs */
        div[data-testid="stSelectbox"] label,
        div[data-testid="stSlider"] label,
        div[data-testid="stNumberInput"] label,
        div[data-testid="stToggle"] label,
        div[data-testid="stSegmentedControl"] label {{
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            color: {MUTED} !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        div[data-testid="stHorizontalBlock"] {{
            gap: 0.6rem;
        }}
        /* Phase 2 Health Index & Priority components */
        .fd-health-score {{
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.55rem;
            font-weight: 800;
            line-height: 1.05;
        }}
        .fd-health-bar-bg {{
            width: 100%;
            height: 9px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.42rem 0 0.55rem 0;
        }}
        .fd-health-bar-fill {{
            height: 100%;
            border-radius: 999px;
        }}
        .fd-prio-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.55rem;
            margin: 0 0 0.65rem 0;
        }}
        .fd-prio-cell {{
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left-width: 3px;
            border-radius: 6px;
            padding: 0.42rem 0.65rem;
        }}
        .fd-reason-list {{
            margin: 0.35rem 0 0.2rem 1.05rem;
            padding: 0;
            font-size: 0.77rem;
            color: {INK};
            line-height: 1.45;
        }}
        .fd-formula-box {{
            background: #F8FAFC;
            border: 1px solid #DCE3EC;
            border-radius: 6px;
            padding: 0.48rem 0.75rem;
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-size: 0.74rem;
            color: {INK};
            margin: 0.2rem 0 0.5rem 0;
            line-height: 1.45;
        }}
        .fd-audio-note {{
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 3px solid #D97706;
            border-radius: 6px;
            padding: 0.46rem 0.72rem;
            font-size: 0.75rem;
            color: #78350F;
            margin: 0.15rem 0 0.55rem 0;
            line-height: 1.38;
        }}
        .fd-meta-diff {{
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 3px solid {ACCENT};
            border-radius: 6px;
            padding: 0.4rem 0.68rem;
            font-size: 0.74rem;
            color: {INK};
            margin: 0.35rem 0 0.5rem 0;
        }}
        /* Remove footer clutter */
        footer {{ visibility: hidden; }}
        /* Subtle industrial pulse ONLY on active sensor & fault zone */
        @keyframes fd-pulse {{
            0%, 100% {{ opacity: 0.10; }}
            50% {{ opacity: 0.30; }}
        }}
        @keyframes fd-sensor-ring {{
            0% {{ opacity: 0.75; transform: scale(1); }}
            70% {{ opacity: 0.08; transform: scale(2.05); }}
            100% {{ opacity: 0.0; transform: scale(2.15); }}
        }}
        .fd-pulse {{ animation: fd-pulse 1.9s ease-in-out infinite; }}
        .fd-sensor-pulse {{
            transform-box: fill-box;
            transform-origin: center;
            animation: fd-sensor-ring 2.0s ease-out infinite;
        }}
        .fd-cad-part {{ cursor: help; }}
        .fd-table-wrap {{
            width: 100%;
            overflow-x: auto;
        }}
        .fd-clean-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.79rem;
            margin-top: 0.2rem;
        }}
        .fd-clean-table th {{
            text-align: left;
            color: {SUBTLE};
            font-size: 0.67rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 0.38rem 0.45rem;
            border-bottom: 1px solid #CBD5E1;
        }}
        .fd-clean-table th.num, .fd-clean-table td.num {{
            text-align: right;
            font-family: 'Cascadia Mono', Consolas, monospace;
            font-variant-numeric: tabular-nums;
        }}
        .fd-clean-table td {{
            padding: 0.36rem 0.45rem;
            border-bottom: 1px solid #EEF2F6;
            color: {INK};
        }}
        </style>
        """
    )


def header_logo_svg() -> str:
    return (
        '<svg width="34" height="34" viewBox="0 0 36 36" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="1" y="1" width="34" height="34" rx="7" fill="#1E293B" stroke="#334155" stroke-width="1.2"/>'
        '<circle cx="18" cy="18" r="10.5" fill="none" stroke="#64748B" stroke-width="2" stroke-dasharray="3 2.5"/>'
        '<polyline points="7,18 11,18 13.5,11 16.5,25 19.5,13.5 22,21.5 24.5,18 29,18" '
        'fill="none" stroke="#F97316" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


def render_machine_svg(
    machine_type: str,
    fault: str,
    sensor_mount: str,
    rpm: float,
    asset_id: str,
    uid: str = "mon",
    bearing_model: str = "",
) -> str:
    """Precision CAD-style rotating-asset schematic with component tags, tooltips, and active sensor pulse."""
    color = fd_core.CLASS_COLORS.get(fault, "#475569")
    status_bg = {
        "healthy": "#F0FDF7",
        "imbalance": "#FFFBEB",
        "misalignment": "#FFF7ED",
        "bearing_fault": "#FEF2F2",
        "looseness": "#FEF2F2",
    }.get(fault, "#F8FAFC")
    tag_text = {
        "healthy": "STATUS: NOMINAL",
        "imbalance": "ZONE: 1X ROTOR",
        "misalignment": "ZONE: COUPLING",
        "bearing_fault": "ZONE: BEARING HSG",
        "looseness": "ZONE: BASEPLATE",
    }.get(fault, "MONITORING")

    unit_name = fd_core.MACHINE_LABELS.get(machine_type, machine_type.upper()).upper()
    comp_id, comp_desc = COMPONENT_TAG.get(machine_type, ("UNIT-01", unit_name.title()))
    is_housing = sensor_mount == "bearing_housing"
    mount_short = "DE-01 (BRG HSG)" if is_housing else "MB-01 (BASE)"
    sensor_pos_code = "DE-01" if is_housing else "MB-01"
    mount_title = "Bearing Housing — direct path to rolling-element impacts" if is_housing else "Motor Base — structural mount path (attenuates high-frequency impacts)"
    brg_label = html.escape(bearing_model) if bearing_model else "STD"
    safe_id = html.escape(str(asset_id))
    safe_unit = html.escape(unit_name)
    safe_comp_desc = html.escape(comp_desc)
    f1 = rpm / 60.0

    # Driven unit CAD geometry (static schematic; hover reveals engineering <title> tooltip)
    if machine_type == "pump":
        driven_unit = (
            f'<g class="fd-cad-part">'
            f'<title>{comp_id} · {safe_comp_desc} | Operating speed: {rpm:.0f} RPM ({f1:.1f} Hz)</title>'
            '<rect x="282" y="79" width="32" height="19" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.5"/>'
            '<rect x="310" y="74" width="6" height="29" rx="1" fill="#CBD5E1" stroke="#334155" stroke-width="1.4"/>'
            '<rect x="255" y="34" width="18" height="24" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.5"/>'
            '<rect x="250" y="30" width="28" height="6" rx="1" fill="#CBD5E1" stroke="#334155" stroke-width="1.4"/>'
            '<path d="M236 116 L236 72 C236 53, 290 53, 290 72 L290 116 Z" fill="#F8FAFC" stroke="#1E293B" stroke-width="1.8"/>'
            '<circle cx="263" cy="88" r="19" fill="#E2E8F0" stroke="#334155" stroke-width="1.4"/>'
            '<path d="M263 88 L258 72 A17 17 0 0 1 268 72 Z" fill="#94A3B8"/>'
            '<path d="M263 88 L279 83 A17 17 0 0 1 279 93 Z" fill="#94A3B8"/>'
            '<path d="M263 88 L268 104 A17 17 0 0 1 258 104 Z" fill="#94A3B8"/>'
            '<path d="M263 88 L247 93 A17 17 0 0 1 247 83 Z" fill="#94A3B8"/>'
            '<circle cx="263" cy="88" r="5" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.6"/>'
            '</g>'
        )
    elif machine_type == "fan":
        driven_unit = (
            f'<g class="fd-cad-part">'
            f'<title>{comp_id} · {safe_comp_desc} | Operating speed: {rpm:.0f} RPM ({f1:.1f} Hz)</title>'
            '<circle cx="266" cy="88" r="35" fill="#F8FAFC" stroke="#1E293B" stroke-width="1.8"/>'
            '<circle cx="266" cy="88" r="30" fill="none" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4 3"/>'
            '<path d="M266 88 L258 62 A27 27 0 0 1 274 62 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L287 69 A27 27 0 0 1 293 83 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L291 96 A27 27 0 0 1 281 109 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L274 114 A27 27 0 0 1 258 114 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L245 107 A27 27 0 0 1 239 93 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L241 80 A27 27 0 0 1 251 67 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<circle cx="266" cy="88" r="7.5" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.6"/>'
            '<circle cx="266" cy="88" r="2.8" fill="#1E293B"/>'
            '</g>'
        )
    elif machine_type == "compressor":
        driven_unit = (
            f'<g class="fd-cad-part">'
            f'<title>{comp_id} · {safe_comp_desc} | Operating speed: {rpm:.0f} RPM ({f1:.1f} Hz)</title>'
            '<rect x="234" y="54" width="68" height="64" rx="5" fill="#F8FAFC" stroke="#1E293B" stroke-width="1.8"/>'
            '<line x1="246" y1="54" x2="246" y2="118" stroke="#94A3B8" stroke-width="1.6"/>'
            '<line x1="258" y1="54" x2="258" y2="118" stroke="#94A3B8" stroke-width="1.6"/>'
            '<line x1="270" y1="54" x2="270" y2="118" stroke="#94A3B8" stroke-width="1.6"/>'
            '<line x1="282" y1="54" x2="282" y2="118" stroke="#94A3B8" stroke-width="1.6"/>'
            '<rect x="247" y="38" width="42" height="16" rx="2.5" fill="#E2E8F0" stroke="#334155" stroke-width="1.5"/>'
            '<rect x="261" y="30" width="14" height="8" rx="1.5" fill="#CBD5E1" stroke="#334155" stroke-width="1.3"/>'
            '<circle cx="312" cy="70" r="8.5" fill="#FFFFFF" stroke="#334155" stroke-width="1.5"/>'
            '<line x1="312" y1="70" x2="316" y2="65" stroke="#C2410C" stroke-width="1.5" stroke-linecap="round"/>'
            '<line x1="302" y1="70" x2="304" y2="70" stroke="#334155" stroke-width="1.5"/>'
            '</g>'
        )
    else:  # conveyor_motor
        driven_unit = (
            f'<g class="fd-cad-part">'
            f'<title>{comp_id} · {safe_comp_desc} | Operating speed: {rpm:.0f} RPM ({f1:.1f} Hz)</title>'
            '<rect x="233" y="69" width="84" height="36" rx="18" fill="#E2E8F0" stroke="#1E293B" stroke-width="1.8"/>'
            '<line x1="251" y1="74" x2="299" y2="74" stroke="#64748B" stroke-width="1.4" stroke-dasharray="6 4"/>'
            '<line x1="251" y1="100" x2="299" y2="100" stroke="#64748B" stroke-width="1.4" stroke-dasharray="6 4"/>'
            '<circle cx="251" cy="87" r="11" fill="#FFFFFF" stroke="#334155" stroke-width="1.5"/>'
            '<circle cx="299" cy="87" r="11" fill="#FFFFFF" stroke="#334155" stroke-width="1.5"/>'
            '<line x1="251" y1="78" x2="251" y2="96" stroke="#64748B" stroke-width="1.3"/>'
            '<line x1="242" y1="87" x2="260" y2="87" stroke="#64748B" stroke-width="1.3"/>'
            '<line x1="299" y1="78" x2="299" y2="96" stroke="#64748B" stroke-width="1.3"/>'
            '<line x1="290" y1="87" x2="308" y2="87" stroke="#64748B" stroke-width="1.3"/>'
            '</g>'
        )

    # Diagnostic region highlight (only highlighted zone pulses subtly)
    if fault == "healthy":
        fault_fx = (
            f'<circle cx="173" cy="88" r="16" fill="none" stroke="{color}" stroke-width="1.3" stroke-dasharray="3 3" opacity="0.55"/>'
            f'<circle cx="266" cy="88" r="24" fill="none" stroke="{color}" stroke-width="1.1" stroke-dasharray="4 4" opacity="0.4"/>'
        )
    elif fault == "imbalance":
        fault_fx = (
            f'<g class="fd-cad-part">'
            f'<title>Highlighted Region: {comp_id} Rotor (1X unbalance indicator)</title>'
            f'<circle cx="266" cy="88" r="28" fill="{color}" class="fd-pulse"/>'
            f'<path d="M242 54 C255 44, 277 44, 290 54" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>'
            f'<path d="M242 122 C255 132, 277 132, 290 122" fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>'
            '</g>'
        )
    elif fault == "misalignment":
        fault_fx = (
            f'<g class="fd-cad-part">'
            f'<title>Highlighted Region: CPL-01 Flexible Coupling (2X/3X offset indicator)</title>'
            f'<rect x="196" y="62" width="22" height="52" rx="4" fill="{color}" class="fd-pulse"/>'
            f'<line x1="204" y1="48" x2="204" y2="128" stroke="{color}" stroke-width="1.7" stroke-dasharray="4 3"/>'
            f'<line x1="211" y1="48" x2="211" y2="128" stroke="{color}" stroke-width="1.3" stroke-dasharray="2 3" opacity="0.7"/>'
            f'<path d="M188 53 L200 53 M214 123 L226 123" stroke="{color}" stroke-width="2.0" stroke-linecap="round"/>'
            '</g>'
        )
    elif fault == "bearing_fault":
        fault_fx = (
            f'<g class="fd-cad-part">'
            f'<title>Highlighted Region: BRG-01 Housing · Model {brg_label} (envelope impact indicator)</title>'
            f'<circle cx="173" cy="88" r="24" fill="{color}" class="fd-pulse"/>'
            f'<circle cx="173" cy="88" r="16" fill="none" stroke="{color}" stroke-width="1.9"/>'
            f'<circle cx="173" cy="88" r="22" fill="none" stroke="{color}" stroke-width="1.1" stroke-dasharray="3 3"/>'
            '</g>'
        )
    else:  # looseness
        fault_fx = (
            f'<g class="fd-cad-part">'
            f'<title>Highlighted Region: BASE-01 Anchor Bolts &amp; Baseplate (looseness indicator)</title>'
            f'<path d="M74 146 L81 139 L88 146 M140 146 L147 139 L154 146 M280 146 L287 139 L294 146" '
            f'fill="none" stroke="{color}" stroke-width="2.1" stroke-linecap="round" class="fd-pulse"/>'
            f'<rect x="46" y="130" width="276" height="12" rx="2" fill="{color}" class="fd-pulse"/>'
            '</g>'
        )

    # Accelerometer sensor position follows sensor_mount (with subtle active sensor ring pulse)
    if is_housing:
        sx, sy = 173, 62
        sensor_svg = (
            f'<g class="fd-cad-part">'
            f'<title>ACCEL-01 · {html.escape(mount_title)} · Position: DE-01</title>'
            f'<line x1="{sx}" y1="{sy}" x2="{sx}" y2="41" stroke="#1E293B" stroke-width="1.6"/>'
            f'<rect x="{sx - 6}" y="34" width="12" height="9" rx="1.5" fill="#1E293B"/>'
            f'<path d="M{sx} 34 C{sx} 27, {sx + 20} 27, {sx + 26} 32" fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="2 1.5"/>'
            f'<circle cx="{sx}" cy="{sy}" r="4.6" fill="none" stroke="{color}" stroke-width="1.5" class="fd-sensor-pulse"/>'
            f'<circle cx="{sx}" cy="{sy}" r="4.2" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
            f'<rect x="{sx + 9}" y="32" width="76" height="13" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>'
            f'<text x="{sx + 13}" y="41" font-size="6.8" font-weight="700" fill="#1E293B" font-family="Consolas, monospace">ACCEL-01·{sensor_pos_code}</text>'
            '</g>'
        )
        inactive_hint = (
            '<circle cx="108" cy="130" r="2.6" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="1.5 1.5"/>'
        )
    else:
        sx, sy = 108, 130
        sensor_svg = (
            f'<g class="fd-cad-part">'
            f'<title>ACCEL-01 · {html.escape(mount_title)} · Position: MB-01</title>'
            f'<line x1="{sx}" y1="{sy}" x2="{sx}" y2="147" stroke="#1E293B" stroke-width="1.6"/>'
            f'<rect x="{sx - 6}" y="145" width="12" height="9" rx="1.5" fill="#1E293B"/>'
            f'<path d="M{sx + 6} 149 C{sx + 16} 149, {sx + 18} 154, {sx + 26} 153" fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="2 1.5"/>'
            f'<circle cx="{sx}" cy="{sy}" r="4.6" fill="none" stroke="{color}" stroke-width="1.5" class="fd-sensor-pulse"/>'
            f'<circle cx="{sx}" cy="{sy}" r="4.2" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
            f'<rect x="{sx - 85}" y="144" width="76" height="13" rx="3" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>'
            f'<text x="{sx - 81}" y="153" font-size="6.8" font-weight="700" fill="#1E293B" font-family="Consolas, monospace">ACCEL-01·{sensor_pos_code}</text>'
            '</g>'
        )
        inactive_hint = (
            '<circle cx="173" cy="62" r="2.6" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="1.5 1.5"/>'
        )

    pat_id = f"fdgrid_{html.escape(uid)}"
    return (
        f'<svg viewBox="0 0 360 182" width="100%" height="182" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:{status_bg}; border:1px solid #D5DCE4; border-radius:8px; display:block;">'
        f'<defs><pattern id="{pat_id}" width="18" height="18" patternUnits="userSpaceOnUse">'
        '<path d="M 18 0 L 0 0 0 18" fill="none" stroke="#CBD5E1" stroke-width="0.45" opacity="0.55"/>'
        '</pattern></defs>'
        f'<rect width="360" height="182" fill="url(#{pat_id})"/>'
        # Top status strip inside blueprint
        f'<rect x="10" y="9" width="130" height="18" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>'
        f'<circle cx="20" cy="18" r="3.4" fill="{color}"/>'
        f'<text x="28" y="21" font-size="7.6" font-weight="700" fill="{color}" font-family="Consolas, monospace">{tag_text}</text>'
        f'<text x="349" y="21" text-anchor="end" font-size="7.8" font-weight="700" fill="#475569" font-family="Consolas, monospace">{safe_id} · {rpm:.0f} RPM ({f1:.1f} HZ)</text>'
        # Floor hatching + baseplate
        '<line x1="30" y1="142" x2="334" y2="142" stroke="#64748B" stroke-width="1.3"/>'
        '<path d="M40 142 L34 148 M56 142 L50 148 M72 142 L66 148 M194 142 L188 148 M210 142 L204 148 M226 142 L220 148 M242 142 L236 148 M258 142 L252 148 M316 142 L310 148" stroke="#94A3B8" stroke-width="1"/>'
        '<g class="fd-cad-part">'
        '<title>BASE-01 · Steel Baseplate &amp; Anchor Bolts (alternate sensor mount MB-01)</title>'
        '<rect x="46" y="130" width="276" height="12" rx="2" fill="#CBD5E1" stroke="#1E293B" stroke-width="1.6"/>'
        '<rect x="74" y="125" width="14" height="5" rx="1" fill="#475569"/>'
        '<rect x="140" y="125" width="14" height="5" rx="1" fill="#475569"/>'
        '<rect x="280" y="125" width="14" height="5" rx="1" fill="#475569"/>'
        '</g>'
        # Motor unit (left)
        '<g class="fd-cad-part">'
        f'<title>MTR-01 · Induction Drive Motor · {rpm:.0f} RPM</title>'
        '<rect x="58" y="54" width="90" height="68" rx="5" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.8"/>'
        '<line x1="72" y1="64" x2="134" y2="64" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="72" y1="73" x2="134" y2="73" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="72" y1="103" x2="134" y2="103" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="72" y1="112" x2="134" y2="112" stroke="#94A3B8" stroke-width="1.6"/>'
        '<rect x="85" y="42" width="36" height="12" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.4"/>'
        '<rect x="44" y="64" width="14" height="48" rx="3" fill="#CBD5E1" stroke="#1E293B" stroke-width="1.5"/>'
        '<rect x="68" y="122" width="14" height="8" fill="#94A3B8" stroke="#334155" stroke-width="1.2"/>'
        '<rect x="126" y="122" width="14" height="8" fill="#94A3B8" stroke="#334155" stroke-width="1.2"/>'
        '</g>'
        # Drive shaft
        '<rect x="148" y="82" width="88" height="12" fill="#94A3B8" stroke="#1E293B" stroke-width="1.4"/>'
        # Pillow-block bearing housing + visible rolling elements
        '<g class="fd-cad-part">'
        f'<title>BRG-01 · Pillow-Block Bearing Housing · Model {brg_label} (primary sensor mount DE-01)</title>'
        '<rect x="160" y="64" width="26" height="48" rx="4" fill="#E2E8F0" stroke="#1E293B" stroke-width="1.6"/>'
        '<circle cx="173" cy="88" r="10.5" fill="#FFFFFF" stroke="#334155" stroke-width="1.3"/>'
        '<circle cx="173" cy="79.5" r="1.7" fill="#475569"/>'
        '<circle cx="180.4" cy="83.7" r="1.7" fill="#475569"/>'
        '<circle cx="180.4" cy="92.3" r="1.7" fill="#475569"/>'
        '<circle cx="173" cy="96.5" r="1.7" fill="#475569"/>'
        '<circle cx="165.6" cy="92.3" r="1.7" fill="#475569"/>'
        '<circle cx="165.6" cy="83.7" r="1.7" fill="#475569"/>'
        '<circle cx="173" cy="88" r="5" fill="#CBD5E1" stroke="#334155" stroke-width="1.2"/>'
        '<rect x="166" y="112" width="14" height="18" fill="#CBD5E1" stroke="#334155" stroke-width="1.4"/>'
        '</g>'
        # Flexible coupling
        '<g class="fd-cad-part">'
        '<title>CPL-01 · Flexible Shaft Coupling</title>'
        '<rect x="199" y="71" width="16" height="34" rx="2" fill="#334155" stroke="#0F172A" stroke-width="1.4"/>'
        '<line x1="207" y1="71" x2="207" y2="105" stroke="#F97316" stroke-width="1.8"/>'
        '</g>'
        f'{driven_unit}'
        f'{fault_fx}'
        f'{inactive_hint}'
        f'{sensor_svg}'
        # Component ID tags (spaced cleanly to prevent any overlap)
        '<text x="103" y="88" text-anchor="middle" font-size="8.0" font-weight="700" fill="#334155" font-family="Consolas, monospace">MTR-01</text>'
        '<text x="103" y="97" text-anchor="middle" font-size="6.4" font-weight="600" fill="#64748B" font-family="Consolas, monospace">DRIVE MOTOR</text>'
        '<text x="173" y="121" text-anchor="middle" font-size="5.8" font-weight="700" fill="#475569" font-family="Consolas, monospace">BRG-01</text>'
        '<text x="207" y="116" text-anchor="middle" font-size="5.8" font-weight="700" fill="#475569" font-family="Consolas, monospace">CPL-01</text>'
        '<text x="12" y="171" text-anchor="start" font-size="6.4" font-weight="700" fill="#94A3B8" font-family="Consolas, monospace">BASE-01</text>'
        f'<text x="148" y="171" text-anchor="middle" font-size="6.6" font-weight="700" fill="#64748B" font-family="Consolas, monospace">MOUNT: {mount_short}</text>'
        f'<text x="348" y="171" text-anchor="end" font-size="6.6" font-weight="700" fill="#475569" font-family="Consolas, monospace">{comp_id} · {safe_unit}</text>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_bundle() -> dict[str, Any]:
    return fd_core.load_bundle(MODEL_DIR)


@st.cache_resource(show_spinner=False)
def _resolve_data_base_url() -> str:
    """Read optional public dataset base URL from env or Streamlit secrets (never hardcoded)."""
    import os
    env_url = os.environ.get("FD_DATA_BASE_URL", "").strip()
    if env_url:
        return env_url
    try:
        secret_url = st.secrets.get("FD_DATA_BASE_URL", "")
        return str(secret_url).strip() if secret_url else ""
    except Exception:
        return ""


@st.cache_resource(show_spinner=False)
def get_datasets() -> dict[str, Any]:
    """Lazily load competition datasets via mmap; optionally download verified assets when configured."""
    base_url = _resolve_data_base_url()
    provider_report = fd_data_provider.provision_datasets(
        BASE_DIR,
        base_url=base_url or None,
        download_missing=True,
        verify_existing_hash=False,
        include_feature_caches=True,
    )
    req = (
        DATA_DIR / "train_machines.csv",
        DATA_DIR / "test_machines.csv",
        DATA_DIR / "train_vibration.npy",
        DATA_DIR / "test_vibration.npy",
    )
    if not all(p.exists() for p in req):
        return {
            "available": False,
            "mode": "cloud_upload",
            "provider_errors": provider_report.get("errors", []),
            "provider_report": provider_report,
            "train_df": pd.DataFrame(),
            "test_df": pd.DataFrame(),
            "train_vib": None,
            "test_vib": None,
            "F_train": None,
            "F_test": None,
        }
    train_df = pd.read_csv(DATA_DIR / "train_machines.csv")
    test_df = pd.read_csv(DATA_DIR / "test_machines.csv")
    train_df["bearing_model"] = train_df["bearing_model"].astype(str)
    test_df["bearing_model"] = test_df["bearing_model"].astype(str)
    train_vib = np.load(DATA_DIR / "train_vibration.npy", mmap_mode="r")
    test_vib = np.load(DATA_DIR / "test_vibration.npy", mmap_mode="r")
    provider_errors = list(provider_report.get("errors", []))
    F_tr = None
    f_tr_path = CACHE_DIR / "F_train.pkl"
    if f_tr_path.exists():
        ok_ftr, err_ftr = fd_data_provider.verify_manifest_asset_before_load("f_train", f_tr_path)
        if ok_ftr:
            F_tr = pd.read_pickle(f_tr_path).astype(np.float32)
        elif err_ftr:
            provider_errors.append(f"Skipped F_train.pkl: {err_ftr}")
    F_te = None
    f_te_path = CACHE_DIR / "F_test.pkl"
    if f_te_path.exists():
        ok_fte, err_fte = fd_data_provider.verify_manifest_asset_before_load("f_test", f_te_path)
        if ok_fte:
            F_te = pd.read_pickle(f_te_path).astype(np.float32)
        elif err_fte:
            provider_errors.append(f"Skipped F_test.pkl: {err_fte}")
    return {
        "available": True,
        "mode": "full",
        "provider_errors": provider_errors,
        "provider_report": provider_report,
        "train_df": train_df,
        "test_df": test_df,
        "train_vib": train_vib,
        "test_vib": test_vib,
        "F_train": F_tr,
        "F_test": F_te,
    }


@st.cache_data(show_spinner=False)
def get_presets_and_baselines() -> tuple[dict[str, int], list[int]]:
    """Pick 5 high-confidence textbook presets covering all 4 machine types + 8 healthy baselines."""
    ds = get_datasets()
    if not ds.get("available", True) or ds["train_df"].empty:
        return {}, []
    bundle = get_bundle()
    train_df = ds["train_df"]
    F_tr = ds["F_train"]
    target_mt = {
        "healthy": "pump",
        "imbalance": "fan",
        "misalignment": "compressor",
        "bearing_fault": "pump",
        "looseness": "conveyor_motor",
    }
    presets: dict[str, int] = {}
    baselines: list[int] = []
    classes = bundle["classes"]

    if F_tr is not None:
        sample_idxs: list[int] = []
        for cls in FAULT_ORDER:
            sub = train_df[(train_df["label"] == cls) & (train_df["machine_type"] == target_mt[cls])].head(60)
            if sub.empty:
                sub = train_df[train_df["label"] == cls].head(60)
            sample_idxs.extend(sub.index.tolist())
        G_s = fd_core.apply_healthy_ridges(F_tr.iloc[sample_idxs].reset_index(drop=True), bundle["ridges"])
        pred = fd_core.predict_from_642(G_s, bundle, use_offsets=True)
        for cls in FAULT_ORDER:
            cls_i = classes.index(cls)
            best_idx, best_p = None, -1.0
            for k, row_idx in enumerate(sample_idxs):
                if train_df.at[row_idx, "label"] == cls and pred["pred_label"][k] == cls:
                    p = float(pred["p_ens"][k, cls_i])
                    if p > best_p:
                        best_p = p
                        best_idx = int(row_idx)
            if best_idx is None:
                best_idx = int(train_df.index[train_df["label"] == cls][0])
            presets[cls] = best_idx

        # 8 clean healthy baselines (2 per machine type)
        for mt in fd_core.MACHINE_TYPES:
            sub = train_df[(train_df["label"] == "healthy") & (train_df["machine_type"] == mt)].head(40)
            G_h = fd_core.apply_healthy_ridges(F_tr.iloc[sub.index].reset_index(drop=True), bundle["ridges"])
            p_h = fd_core.predict_from_642(G_h, bundle, use_offsets=True)["p_ens"][:, classes.index("healthy")]
            top_local = np.argsort(p_h)[::-1][:2]
            for loc in top_local:
                baselines.append(int(sub.index[loc]))
    else:
        for cls in FAULT_ORDER:
            presets[cls] = int(train_df.index[train_df["label"] == cls][0])
        for mt in fd_core.MACHINE_TYPES:
            baselines.extend(train_df[(train_df["label"] == "healthy") & (train_df["machine_type"] == mt)].head(2).index.tolist())

    return presets, baselines


def bearing_row_for(bundle: dict[str, Any], bearing_model: str) -> dict[str, Any]:
    return fd_inference.bearing_row_for(bundle, bearing_model)


@st.cache_resource(show_spinner=False)
def get_healthy_reference() -> dict[str, Any] | None:
    """Return empirical healthy-class P50–P99.5 reference quantiles.

    Prefers live computation from `F_train.pkl` + `train_machines.csv`, and
    falls back to the verified precomputed `data/healthy_ref.json` artifact
    derived from the exact same 5,821 healthy training windows.
    """
    bundle = get_bundle()
    ds = get_datasets()
    if ds["F_train"] is not None and not ds["train_df"].empty:
        return fd_phase2.compute_healthy_reference(ds["F_train"], ds["train_df"], bundle["ridges"])
    return fd_data_provider.load_healthy_reference_json(DATA_DIR / "healthy_ref.json")


@st.cache_data(show_spinner=False)
def get_oof_failure_report() -> dict[str, Any] | None:
    if not OOF_CACHE_PATH.exists():
        return None
    ok, _ = fd_data_provider.validate_oof_schema(OOF_CACHE_PATH)
    if not ok:
        return None
    bundle = get_bundle()
    ds = get_datasets()
    if ds["F_train"] is None or ds["train_df"].empty:
        return None
    with np.load(OOF_CACHE_PATH, allow_pickle=False) as z:
        oof_data = {k: z[k] for k in z.files}
    return fd_phase2.compute_oof_failure_analysis(oof_data, ds["train_df"], ds["F_train"], bundle["ridges"])


def score_dataset_row(source: str, idx: int, use_offsets: bool) -> dict[str, Any]:
    bundle = get_bundle()
    ds = get_datasets()
    df = ds["train_df"] if source == "Train set" else ds["test_df"]
    vib = ds["train_vib"] if source == "Train set" else ds["test_vib"]
    F_cache = ds["F_train"] if source == "Train set" else ds["F_test"]
    meta_row = df.iloc[idx].to_dict()
    sig = np.asarray(vib[idx], dtype=np.float32)
    F_row = F_cache.iloc[[idx]].reset_index(drop=True) if F_cache is not None else None
    out = fd_inference.predict_machine(sig, meta_row, bundle, use_offsets=use_offsets, F_row=F_row)
    return {
        "meta": meta_row,
        "sig": sig,
        "pred": out["pred"],
        "diag": out["diag"],
        "F_row": out["F_row"],
        "G_row": out["G_row"],
        "model_version": out["model_version"],
    }


def parse_uploaded_signals(uploaded_file) -> tuple[np.ndarray | None, str | None]:
    """Delegate strict CSV/NPY validation to fd_inference (no Streamlit dependency)."""
    raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    name = str(getattr(uploaded_file, "name", ""))
    return fd_inference.validate_and_parse_signals(raw, name, max_bytes=MAX_UPLOAD_BYTES)


@st.cache_data(show_spinner=False)
def _cached_templates_from_bytes(sig_bytes: bytes, meta_items: tuple[tuple[str, Any], ...]) -> dict[str, bytes]:
    sig = np.frombuffer(sig_bytes, dtype=np.float32).copy()
    return fd_inference.build_input_templates(sig, dict(meta_items))


def build_input_templates(sig: np.ndarray, meta_row: dict[str, Any]) -> dict[str, bytes]:
    """Cache templates keyed by actual signal content + metadata (never Asset ID alone)."""
    sig_f32 = np.asarray(sig, dtype=np.float32).reshape(fd_core.FS)
    meta_items = tuple((c, meta_row.get(c, "")) for c in fd_inference.TEMPLATE_META_COLS)
    return _cached_templates_from_bytes(sig_f32.tobytes(), meta_items)


def build_diagnostic_summary(
    meta: dict[str, Any],
    diag: dict[str, Any],
    pred_label: str,
    conf: float,
) -> dict[str, str]:
    """Compute strictly factual diagnostic evidence from real signal indicators."""
    o1 = max(float(diag["order_amps"][1]), 1e-6)
    o2 = float(diag["order_amps"][2])
    o3 = float(diag["order_amps"][3])
    o46 = sum(float(diag["order_amps"][k]) for k in (4, 5, 6))
    r21 = o2 / o1
    r31 = o3 / o1
    r46 = o46 / o1
    rms = float(diag["rms"])
    crest = float(diag["crest"])
    kurt = float(diag["kurt"])
    bp_kurt = float(diag["bp_kurt"])
    bpfo = float(diag["bpfo_hz"])
    bpfi = float(diag["bpfi_hz"])
    bsf2 = float(diag["bsf2_hz"])
    f1 = float(diag["f1"])
    brg = str(meta.get("bearing_model", "STD"))

    if pred_label == "bearing_fault":
        dominant = f"BP Kurtosis {bp_kurt:.2f} · Crest {crest:.2f}"
        evidence = f"Consistent with bearing-related impulsiveness (400–980 Hz envelope). Ref {brg}: BPFO {bpfo:.1f} Hz, BPFI {bpfi:.1f} Hz, 2×BSF {bsf2:.1f} Hz."
    elif pred_label == "imbalance":
        dominant = f"1X Harmonic {diag['order_amps'][1]:.3f} g ({f1:.1f} Hz)"
        evidence = f"Elevated 1X relative to higher orders (2X/1X = {r21:.2f}×, 3X/1X = {r31:.2f}×, RMS {rms:.3f} g)."
    elif pred_label == "misalignment":
        dominant = f"2X/1X = {r21:.2f}× · 3X/1X = {r31:.2f}×"
        evidence = f"Elevated coupling-order harmonics (1X {diag['order_amps'][1]:.3f} g, 2X {o2:.3f} g, 3X {o3:.3f} g)."
    elif pred_label == "looseness":
        dominant = f"4–6X/1X = {r46:.2f}× · Crest {crest:.2f}"
        evidence = f"Broad multi-harmonic activity with kurtosis {kurt:.2f} and RMS {rms:.3f} g across {f1:.1f} Hz orders."
    else:
        dominant = f"RMS {rms:.3f} g · Crest {crest:.2f}"
        evidence = f"No dominant fault harmonic indicated (2X/1X = {r21:.2f}×, BP Kurt {bp_kurt:.2f}, Kurt {kurt:.2f})."

    return {
        "condition": fd_core.CLASS_DISPLAY[pred_label],
        "confidence": f"{conf * 100:.1f}%",
        "dominant": dominant,
        "evidence": evidence,
        "action": FAULT_ACTION[pred_label],
    }


# ---------------------------------------------------------------------------
# Altair charts (crisp industrial styling, no overlapping labels)
# ---------------------------------------------------------------------------
def _base_chart_cfg(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0, fill="#FFFFFF")
        .configure_axis(
            gridColor="#E9EEF4",
            domainColor="#CBD5E1",
            tickColor="#CBD5E1",
            labelColor="#475569",
            titleColor="#475569",
            labelFont="Consolas, monospace",
            titleFont="Segoe UI, sans-serif",
            labelFontSize=10,
            titleFontSize=10,
            titleFontWeight="bold",
        )
        .configure_legend(
            orient="top",
            title=None,
            labelColor="#475569",
            labelFontSize=10,
            symbolSize=55,
            offset=4,
        )
        .properties(padding={"left": 6, "right": 18, "top": 10, "bottom": 4})
    )


def build_prob_chart(
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    p_ens: np.ndarray,
    classes: list[str],
    pred_label: str,
) -> alt.Chart:
    rows = []
    for cls in FAULT_ORDER:
        i = classes.index(cls)
        rows.append(
            {
                "Fault": FAULT_SHORT[cls],
                "cls": cls,
                "Ensemble": float(p_ens[i] * 100),
                "LGB": float(p_lgb[i] * 100),
                "XGB": float(p_xgb[i] * 100),
                "Color": fd_core.CLASS_COLORS[cls] if cls == pred_label else "#94A3B8",
                "Label": f"{p_ens[i] * 100:.1f}%",
                "TextX": float(min(p_ens[i] * 100 + 2.2, 102.0)),
            }
        )
    df = pd.DataFrame(rows)
    y_order = [FAULT_SHORT[c] for c in FAULT_ORDER]

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3, height=16)
        .encode(
            x=alt.X(
                "Ensemble:Q",
                scale=alt.Scale(domain=[0, 120]),
                title="Probability (%)",
                axis=alt.Axis(values=[0, 25, 50, 75, 100]),
            ),
            y=alt.Y("Fault:N", sort=y_order, title=None, axis=alt.Axis(labelLimit=110, labelOverlap=False)),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("Fault:N"),
                alt.Tooltip("Ensemble:Q", format=".1f", title="Ensemble %"),
                alt.Tooltip("LGB:Q", format=".1f", title="LightGBM %"),
                alt.Tooltip("XGB:Q", format=".1f", title="XGBoost %"),
            ],
        )
    )
    ticks_lgb = (
        alt.Chart(df)
        .mark_point(shape="diamond", filled=True, size=48, color="#0F172A", opacity=0.85)
        .encode(x="LGB:Q", y=alt.Y("Fault:N", sort=y_order), tooltip=[alt.Tooltip("LGB:Q", format=".1f", title="LightGBM %")])
    )
    ticks_xgb = (
        alt.Chart(df)
        .mark_point(shape="circle", filled=False, strokeWidth=1.8, size=56, color="#C2410C")
        .encode(x="XGB:Q", y=alt.Y("Fault:N", sort=y_order), tooltip=[alt.Tooltip("XGB:Q", format=".1f", title="XGBoost %")])
    )
    texts = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, font="Consolas, monospace", fontSize=10.5, fontWeight="bold", color=INK)
        .encode(x="Ensemble:Q", y=alt.Y("Fault:N", sort=y_order), text="Label:N")
    )
    return _base_chart_cfg((bars + ticks_lgb + ticks_xgb + texts).properties(height=152))


def build_harmonic_chart(order_amps: dict[int, float], color: str) -> alt.Chart:
    df = pd.DataFrame(
        [{"Order": f"{o}X", "Amp": float(order_amps[o]), "Label": f"{order_amps[o]:.2f}"} for o in (1, 2, 3, 4, 5, 6)]
    )
    ymax = max(float(df["Amp"].max()) * 1.32, 0.05)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=color, opacity=0.9, size=24)
        .encode(
            x=alt.X("Order:N", sort=["1X", "2X", "3X", "4X", "5X", "6X"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Amp:Q", scale=alt.Scale(domain=[0, ymax]), title="g peak"),
            tooltip=[alt.Tooltip("Order:N"), alt.Tooltip("Amp:Q", format=".4f", title="Amplitude (g)")],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(dy=-6, font="Consolas, monospace", fontSize=9.5, fontWeight="bold", color=MUTED)
        .encode(x=alt.X("Order:N", sort=["1X", "2X", "3X", "4X", "5X", "6X"]), y="Amp:Q", text="Label:N")
    )
    return _base_chart_cfg((bars + labels).properties(height=122))


def build_waveform_chart(
    t: np.ndarray,
    sig: np.ndarray,
    color: str,
    base_sig: np.ndarray | None = None,
) -> alt.Chart:
    step = 2  # 1024 pts — crisp and instant in Vega-Lite
    rows = [{"Time": float(t[i]), "Amp": float(sig[i]), "Series": "Injected" if base_sig is not None else "Signal"} for i in range(0, len(t), step)]
    if base_sig is not None:
        rows.extend([{"Time": float(t[i]), "Amp": float(base_sig[i]), "Series": "Baseline"} for i in range(0, len(t), step)])
    df = pd.DataFrame(rows)
    if base_sig is not None:
        chart = (
            alt.Chart(df)
            .mark_line(strokeWidth=1.2)
            .encode(
                x=alt.X("Time:Q", title="Time (s)"),
                y=alt.Y("Amp:Q", title="Acceleration (g)"),
                color=alt.Color(
                    "Series:N",
                    scale=alt.Scale(domain=["Baseline", "Injected"], range=["#94A3B8", color]),
                ),
                strokeDash=alt.StrokeDash(
                    "Series:N",
                    scale=alt.Scale(domain=["Baseline", "Injected"], range=[[3, 2], [1, 0]]),
                    legend=None,
                ),
                tooltip=[alt.Tooltip("Series:N"), alt.Tooltip("Time:Q", format=".4f", title="Time (s)"), alt.Tooltip("Amp:Q", format=".4f", title="Accel (g)")],
            )
        )
    else:
        chart = (
            alt.Chart(df)
            .mark_line(strokeWidth=1.15, color=color)
            .encode(
                x=alt.X("Time:Q", title="Time (s)"),
                y=alt.Y("Amp:Q", title="Acceleration (g)"),
                tooltip=[alt.Tooltip("Time:Q", format=".4f", title="Time (s)"), alt.Tooltip("Amp:Q", format=".4f", title="Accel (g)")],
            )
        )
    return _base_chart_cfg(chart.interactive(bind_y=False).properties(height=265))


def build_fft_chart(
    freqs: np.ndarray,
    fft_amp: np.ndarray,
    f1: float,
    color: str,
    max_hz: int = 320,
    show_orders: bool = True,
    show_hum: bool = True,
    base_amp: np.ndarray | None = None,
) -> alt.Chart:
    mask = (freqs >= 1) & (freqs <= max_hz)
    f_sub = freqs[mask]
    a_sub = fft_amp[mask]
    if base_amp is not None:
        b_sub = base_amp[mask]
        df = pd.DataFrame(
            {
                "Hz": np.concatenate([f_sub, f_sub]),
                "Amp": np.concatenate([b_sub, a_sub]),
                "Series": (["Baseline"] * len(f_sub)) + (["Injected"] * len(f_sub)),
            }
        )
        line = (
            alt.Chart(df)
            .mark_line(strokeWidth=1.35)
            .encode(
                x=alt.X("Hz:Q", scale=alt.Scale(domain=[0, max_hz]), title="Frequency (Hz)"),
                y=alt.Y("Amp:Q", title="Amplitude (g)"),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Baseline", "Injected"], range=["#94A3B8", color])),
                strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=["Baseline", "Injected"], range=[[3, 2], [1, 0]]), legend=None),
                tooltip=[alt.Tooltip("Series:N"), alt.Tooltip("Hz:Q", format=".1f", title="Freq (Hz)"), alt.Tooltip("Amp:Q", format=".4f", title="Amp (g)")],
            )
        )
    else:
        df = pd.DataFrame({"Hz": f_sub, "Amp": a_sub})
        line = (
            alt.Chart(df)
            .mark_area(line={"color": color, "width": 1.4}, color=color, fillOpacity=0.14)
            .encode(
                x=alt.X("Hz:Q", scale=alt.Scale(domain=[0, max_hz]), title="Frequency (Hz)"),
                y=alt.Y("Amp:Q", title="Amplitude (g)"),
                tooltip=[alt.Tooltip("Hz:Q", format=".1f", title="Freq (Hz)"), alt.Tooltip("Amp:Q", format=".4f", title="Amp (g)")],
            )
        )

    ymax = max(float(a_sub.max()), float(base_amp[mask].max()) if base_amp is not None else 0.0, 0.05) * 1.28
    if base_amp is not None:
        line = line.encode(y=alt.Y("Amp:Q", scale=alt.Scale(domain=[0, ymax]), title="Amplitude (g)"))
    else:
        line = line.encode(y=alt.Y("Amp:Q", scale=alt.Scale(domain=[0, ymax]), title="Amplitude (g)"))
    layers = [line]
    if show_orders:
        ords = [{"Hz": o * f1, "Tag": f"{o}X"} for o in range(1, 11) if o * f1 <= max_hz]
        if ords:
            odf = pd.DataFrame(ords)
            layers.append(
                alt.Chart(odf)
                .mark_rule(color="#334155", strokeDash=[3, 3], strokeWidth=1.0, opacity=0.5)
                .encode(x="Hz:Q", tooltip=[alt.Tooltip("Tag:N"), alt.Tooltip("Hz:Q", format=".1f", title="Hz")])
            )
            layers.append(
                alt.Chart(odf)
                .mark_text(align="center", dy=0, font="Consolas, monospace", fontSize=9, fontWeight="bold", color="#334155")
                .encode(x="Hz:Q", y=alt.value(9), text="Tag:N")
            )
    if show_hum:
        hums = [{"Hz": h, "Tag": f"{int(h)}Hz"} for h in (50.0, 100.0) if h <= max_hz]
        if hums:
            hdf = pd.DataFrame(hums)
            layers.append(
                alt.Chart(hdf)
                .mark_rule(color="#0284C7", strokeDash=[2, 2], strokeWidth=1.0, opacity=0.6)
                .encode(x="Hz:Q", tooltip=[alt.Tooltip("Tag:N", title="Grid Hum")])
            )
            layers.append(
                alt.Chart(hdf)
                .mark_text(align="left", dx=3, font="Consolas, monospace", fontSize=8.5, fontWeight="bold", color="#0369A1")
                .encode(x="Hz:Q", y=alt.value(21), text="Tag:N")
            )
    return _base_chart_cfg(alt.layer(*layers).interactive(bind_y=False).properties(height=265))


def build_envelope_chart(
    freqs: np.ndarray,
    env_amp: np.ndarray,
    diag: dict[str, Any],
    color: str,
    max_hz: int = 420,
    base_env: np.ndarray | None = None,
) -> alt.Chart:
    mask = (freqs >= 3) & (freqs <= max_hz)
    f_sub = freqs[mask]
    e_sub = env_amp[mask]
    if base_env is not None:
        b_sub = base_env[mask]
        df = pd.DataFrame(
            {
                "Hz": np.concatenate([f_sub, f_sub]),
                "Amp": np.concatenate([b_sub, e_sub]),
                "Series": (["Baseline"] * len(f_sub)) + (["Injected"] * len(f_sub)),
            }
        )
        line = (
            alt.Chart(df)
            .mark_line(strokeWidth=1.35)
            .encode(
                x=alt.X("Hz:Q", scale=alt.Scale(domain=[0, max_hz]), title="Envelope Frequency (Hz)"),
                y=alt.Y("Amp:Q", title="Envelope Amp (g)"),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Baseline", "Injected"], range=["#94A3B8", color])),
                strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=["Baseline", "Injected"], range=[[3, 2], [1, 0]]), legend=None),
                tooltip=[alt.Tooltip("Series:N"), alt.Tooltip("Hz:Q", format=".1f", title="Env Freq (Hz)"), alt.Tooltip("Amp:Q", format=".4f", title="Env Amp (g)")],
            )
        )
    else:
        df = pd.DataFrame({"Hz": f_sub, "Amp": e_sub})
        line = (
            alt.Chart(df)
            .mark_area(line={"color": color, "width": 1.4}, color=color, fillOpacity=0.14)
            .encode(
                x=alt.X("Hz:Q", scale=alt.Scale(domain=[0, max_hz]), title="Envelope Frequency (Hz)"),
                y=alt.Y("Amp:Q", title="Envelope Amp (g)"),
                tooltip=[alt.Tooltip("Hz:Q", format=".1f", title="Env Freq (Hz)"), alt.Tooltip("Amp:Q", format=".4f", title="Env Amp (g)")],
            )
        )

    marks = []
    for tag, hz, mcol in [
        ("BPFO", diag["bpfo_hz"], "#DC2626"),
        ("BPFI", diag["bpfi_hz"], "#EA580C"),
        ("2×BSF", diag["bsf2_hz"], "#0284C7"),
    ]:
        if hz <= max_hz:
            marks.append({"Tag": tag, "Hz": float(hz), "Color": mcol})
    layers = [line]
    if marks:
        mdf = pd.DataFrame(marks)
        layers.append(
            alt.Chart(mdf)
            .mark_rule(strokeDash=[4, 3], strokeWidth=1.25, opacity=0.8)
            .encode(x="Hz:Q", color=alt.Color("Color:N", scale=None, legend=None), tooltip=[alt.Tooltip("Tag:N"), alt.Tooltip("Hz:Q", format=".1f", title="Bearing Freq (Hz)")])
        )
        layers.append(
            alt.Chart(mdf)
            .mark_text(align="left", dx=3, font="Consolas, monospace", fontSize=9, fontWeight="bold")
            .encode(x="Hz:Q", y=alt.value(11), text="Tag:N", color=alt.Color("Color:N", scale=None, legend=None))
        )
    return _base_chart_cfg(alt.layer(*layers).interactive(bind_y=False).properties(height=265))


def build_confusion_chart(cm: np.ndarray, classes: list[str]) -> alt.Chart:
    idx_order = [classes.index(c) for c in FAULT_ORDER]
    cm_ord = cm[np.ix_(idx_order, idx_order)]
    labels = [CM_SHORT[c] for c in FAULT_ORDER]
    rows = []
    for i, t_lbl in enumerate(labels):
        row_sum = max(int(cm_ord[i].sum()), 1)
        for j, p_lbl in enumerate(labels):
            cnt = int(cm_ord[i, j])
            pct = 100.0 * cnt / row_sum
            rows.append({"True": t_lbl, "Pred": p_lbl, "Count": cnt, "Recall %": pct, "Text": f"{cnt}"})
    df = pd.DataFrame(rows)
    heat = (
        alt.Chart(df)
        .mark_rect(stroke="#FFFFFF", strokeWidth=1.5)
        .encode(
            x=alt.X("Pred:N", sort=labels, title="Predicted", axis=alt.Axis(labelAngle=0, labelFontSize=9.5, labelPadding=6)),
            y=alt.Y("True:N", sort=labels, title="Actual", axis=alt.Axis(labelFontSize=9.5, labelPadding=6)),
            color=alt.Color("Recall %:Q", scale=alt.Scale(scheme="blues", domain=[0, 100]), legend=None),
            tooltip=["True:N", "Pred:N", "Count:Q", alt.Tooltip("Recall %:Q", format=".1f")],
        )
    )
    txt = (
        alt.Chart(df)
        .mark_text(font="Consolas, monospace", fontSize=11, fontWeight="bold")
        .encode(
            x=alt.X("Pred:N", sort=labels),
            y=alt.Y("True:N", sort=labels),
            text="Text:N",
            color=alt.condition(alt.datum["Recall %"] > 50, alt.value("#FFFFFF"), alt.value(INK)),
        )
    )
    return _base_chart_cfg((heat + txt).properties(height=255))


def build_local_shap_chart(top_df: pd.DataFrame, model_title: str) -> alt.Chart:
    df = top_df.copy()
    df["Short"] = df["feature"].str.slice(0, 26)
    max_abs = max(float(df["contribution"].abs().max()), 1e-4) * 1.25
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=2, height=16)
        .encode(
            x=alt.X("contribution:Q", scale=alt.Scale(domain=[-max_abs, max_abs]), title=f"{model_title} margin contrib"),
            y=alt.Y("Short:N", sort=alt.EncodingSortField(field="contribution", order="descending"), title=None, axis=alt.Axis(labelLimit=175, labelOverlap=False)),
            color=alt.condition(alt.datum["contribution"] >= 0, alt.value(ACCENT), alt.value("#475569")),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("family:N", title="Family"),
                alt.Tooltip("value:Q", format=".4f", title="Actual value"),
                alt.Tooltip("contribution:Q", format="+.4f", title="SHAP margin"),
            ],
        )
    )
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#94A3B8", strokeWidth=1.0).encode(x="x:Q")
    return _base_chart_cfg((zero + bars).properties(height=230))


def build_excess_comparison_chart(excess_df: pd.DataFrame) -> alt.Chart:
    sub = excess_df[excess_df["feature"].isin(["excess_x1b", "excess_x2b", "excess_x3b"])].copy()
    long_rows = []
    for _, r in sub.iterrows():
        long_rows.append({"Harmonic": r["harmonic"], "Series": "Observed (log amp)", "Value": float(r["observed"])})
        long_rows.append({"Harmonic": r["harmonic"], "Series": "Healthy Baseline", "Value": float(r["expected_healthy"])})
    ldf = pd.DataFrame(long_rows)
    chart = (
        alt.Chart(ldf)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            x=alt.X("Value:Q", title="Log harmonic amplitude"),
            y=alt.Y("Harmonic:N", sort=["1X", "2X", "3X"], title=None),
            yOffset="Series:N",
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=["Healthy Baseline", "Observed (log amp)"], range=["#94A3B8", ACCENT]),
            ),
            tooltip=[alt.Tooltip("Harmonic:N"), alt.Tooltip("Series:N"), alt.Tooltip("Value:Q", format=".3f")],
        )
    )
    return _base_chart_cfg(chart.properties(height=155))


def build_offset_f1_chart(cv: dict[str, Any]) -> alt.Chart:
    cls_order = [CM_SHORT[c] for c in FAULT_ORDER]
    pts_rows = []
    seg_rows = []
    for cls in FAULT_ORDER:
        lbl = CM_SHORT[cls]
        f_raw = float(cv["per_class_raw"][cls]["f1"])
        f_off = float(cv["per_class_off"][cls]["f1"])
        pts_rows.append({"Class": lbl, "Mode": "Raw ENS", "F1": f_raw})
        pts_rows.append({"Class": lbl, "Mode": "ENS + W", "F1": f_off})
        seg_rows.append({"Class": lbl, "F1_raw": f_raw, "F1_off": f_off})
    df_pts = pd.DataFrame(pts_rows)
    df_seg = pd.DataFrame(seg_rows)
    ymin = max(0.90, float(df_pts["F1"].min()) - 0.015)

    seg = (
        alt.Chart(df_seg)
        .mark_rule(color="#64748B", strokeWidth=2.0)
        .encode(
            x=alt.X("Class:N", sort=cls_order, title=None, axis=alt.Axis(labelAngle=0, labelPadding=6, labelOverlap=False)),
            y=alt.Y("F1_raw:Q", scale=alt.Scale(domain=[ymin, 1.0], nice=False), title="OOF F1", axis=alt.Axis(format=".3f", labelPadding=4)),
            y2="F1_off:Q",
        )
    )
    pts = (
        alt.Chart(df_pts)
        .mark_point(filled=True, size=95, opacity=1.0)
        .encode(
            x=alt.X("Class:N", sort=cls_order),
            y=alt.Y("F1:Q", scale=alt.Scale(domain=[ymin, 1.0], nice=False)),
            color=alt.Color("Mode:N", scale=alt.Scale(domain=["Raw ENS", "ENS + W"], range=["#64748B", ACCENT])),
            shape=alt.Shape("Mode:N", scale=alt.Scale(domain=["Raw ENS", "ENS + W"], range=["circle", "diamond"])),
            tooltip=[alt.Tooltip("Class:N"), alt.Tooltip("Mode:N"), alt.Tooltip("F1:Q", format=".4f")],
        )
    )
    return _base_chart_cfg((seg + pts).properties(height=220, padding={"left": 8, "right": 8, "top": 4, "bottom": 6}))


def build_subgroup_recall_heatmap(heat_df: pd.DataFrame, x_col: str, x_title: str) -> alt.Chart:
    df = heat_df.copy()
    df["Class"] = df["y_true"].map(CM_SHORT)
    df["XLabel"] = df[x_col].astype(str).replace(
        {
            "bearing_housing": "Bearing Hsg",
            "motor_base": "Motor Base",
            "conveyor_motor": "Conveyor",
            "compressor": "Compressor",
            "fan": "Fan",
            "pump": "Pump",
        }
    )
    df["RecallPct"] = 100.0 * df["recall"]
    df["Label"] = df["RecallPct"].map(lambda v: f"{v:.1f}%")
    cls_order = [CM_SHORT[c] for c in FAULT_ORDER]
    heat = (
        alt.Chart(df)
        .mark_rect(stroke="#FFFFFF", strokeWidth=1.5)
        .encode(
            x=alt.X("XLabel:N", title=x_title, axis=alt.Axis(labelAngle=0, labelFontSize=9.5, labelOverlap=False, labelLimit=120, labelPadding=6)),
            y=alt.Y("Class:N", sort=cls_order, title="True Class", axis=alt.Axis(labelFontSize=9.5, labelPadding=6)),
            color=alt.Color("RecallPct:Q", scale=alt.Scale(scheme="blues", domain=[80, 100]), legend=None),
            tooltip=[
                alt.Tooltip("Class:N", title="Class"),
                alt.Tooltip(f"{x_col}:N", title=x_title),
                alt.Tooltip("count:Q", title="Support"),
                alt.Tooltip("correct:Q", title="Correct"),
                alt.Tooltip("RecallPct:Q", format=".2f", title="Recall %"),
            ],
        )
    )
    txt = (
        alt.Chart(df)
        .mark_text(font="Consolas, monospace", fontSize=10, fontWeight="bold")
        .encode(
            x=alt.X("XLabel:N"),
            y=alt.Y("Class:N", sort=cls_order),
            text="Label:N",
            color=alt.condition(alt.datum["RecallPct"] > 92, alt.value("#FFFFFF"), alt.value(INK)),
        )
    )
    return _base_chart_cfg((heat + txt).properties(height=215))


def build_diff_chart(
    diff_data: dict[str, Any],
    mode: str,
    max_hz: int,
    color: str,
) -> alt.Chart:
    """Plot exact (Injected − Baseline) difference for Waveform, FFT, or Envelope."""
    if mode == "Waveform":
        t = diff_data["t"][::2]
        y = diff_data["diff_sig"][::2]
        df = pd.DataFrame({"X": t, "Diff": y})
        x_enc = alt.X("X:Q", title="Time (s)")
        y_title = "Δ Acceleration (g)"
        x_tip = alt.Tooltip("X:Q", format=".4f", title="Time (s)")
    elif mode == "FFT Spectrum":
        mask = (diff_data["freqs"] >= 1) & (diff_data["freqs"] <= max_hz)
        df = pd.DataFrame({"X": diff_data["freqs"][mask], "Diff": diff_data["diff_fft"][mask]})
        x_enc = alt.X("X:Q", scale=alt.Scale(domain=[0, max_hz]), title="Frequency (Hz)")
        y_title = "Δ Amplitude (g)"
        x_tip = alt.Tooltip("X:Q", format=".1f", title="Freq (Hz)")
    else:
        lim = min(int(max_hz), 600)
        mask = (diff_data["freqs"] >= 3) & (diff_data["freqs"] <= lim)
        df = pd.DataFrame({"X": diff_data["freqs"][mask], "Diff": diff_data["diff_env"][mask]})
        x_enc = alt.X("X:Q", scale=alt.Scale(domain=[0, lim]), title="Envelope Frequency (Hz)")
        y_title = "Δ Envelope Amp (g)"
        x_tip = alt.Tooltip("X:Q", format=".1f", title="Env Freq (Hz)")

    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#94A3B8", strokeDash=[3, 2], strokeWidth=1.0).encode(y="y:Q")
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=1.35, color=color)
        .encode(
            x=x_enc,
            y=alt.Y("Diff:Q", title=y_title),
            tooltip=[x_tip, alt.Tooltip("Diff:Q", format="+.4f", title="Injected − Base (g)")],
        )
    )
    return _base_chart_cfg((zero + line).interactive(bind_y=False).properties(height=265))


def build_asset_compare_prob_chart(res_a: dict[str, Any], res_b: dict[str, Any], classes: list[str]) -> alt.Chart:
    lbl_a = f"A · {res_a['meta']['id']}"
    lbl_b = f"B · {res_b['meta']['id']}"
    pa = res_a["pred"]["p_ens"][0]
    pb = res_b["pred"]["p_ens"][0]
    rows = []
    for cls in FAULT_ORDER:
        idx = classes.index(cls)
        rows.append({"Class": CM_SHORT[cls], "Asset": lbl_a, "Prob": float(pa[idx] * 100.0)})
        rows.append({"Class": CM_SHORT[cls], "Asset": lbl_b, "Prob": float(pb[idx] * 100.0)})
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            x=alt.X("Class:N", sort=[CM_SHORT[c] for c in FAULT_ORDER], title=None, axis=alt.Axis(labelAngle=0, labelOverlap=False)),
            xOffset="Asset:N",
            y=alt.Y("Prob:Q", scale=alt.Scale(domain=[0, 100]), title="Ensemble Prob (%)"),
            color=alt.Color("Asset:N", scale=alt.Scale(domain=[lbl_a, lbl_b], range=["#475569", ACCENT])),
            tooltip=[alt.Tooltip("Asset:N"), alt.Tooltip("Class:N"), alt.Tooltip("Prob:Q", format=".1f", title="Prob %")],
        )
    )
    return _base_chart_cfg(chart.properties(height=225))


def build_asset_compare_spec_chart(res_a: dict[str, Any], res_b: dict[str, Any], mode: str, max_hz: int = 320) -> alt.Chart:
    lbl_a = f"A · {res_a['meta']['id']}"
    lbl_b = f"B · {res_b['meta']['id']}"
    da, db = res_a["diag"], res_b["diag"]
    if mode == "FFT Spectrum":
        mask = (da["freqs"] >= 1) & (da["freqs"] <= max_hz)
        fx = da["freqs"][mask]
        ya, yb = da["fft_amp"][mask], db["fft_amp"][mask]
        x_enc = alt.X("X:Q", scale=alt.Scale(domain=[0, max_hz]), title="Frequency (Hz)")
        y_title = "Amplitude (g)"
    else:
        lim = min(int(max_hz), 600)
        mask = (da["freqs"] >= 3) & (da["freqs"] <= lim)
        fx = da["freqs"][mask]
        ya, yb = da["env_amp"][mask], db["env_amp"][mask]
        x_enc = alt.X("X:Q", scale=alt.Scale(domain=[0, lim]), title="Envelope Frequency (Hz)")
        y_title = "Envelope Amp (g)"
    df = pd.DataFrame(
        {
            "X": np.concatenate([fx, fx]),
            "Y": np.concatenate([ya, yb]),
            "Asset": ([lbl_a] * len(fx)) + ([lbl_b] * len(fx)),
        }
    )
    chart = (
        alt.Chart(df)
        .mark_line(strokeWidth=1.35)
        .encode(
            x=x_enc,
            y=alt.Y("Y:Q", title=y_title),
            color=alt.Color("Asset:N", scale=alt.Scale(domain=[lbl_a, lbl_b], range=["#475569", ACCENT])),
            strokeDash=alt.StrokeDash("Asset:N", scale=alt.Scale(domain=[lbl_a, lbl_b], range=[[3, 2], [1, 0]]), legend=None),
            tooltip=[alt.Tooltip("Asset:N"), alt.Tooltip("X:Q", format=".1f", title="Freq (Hz)"), alt.Tooltip("Y:Q", format=".4f", title="Amp (g)")],
        )
    )
    return _base_chart_cfg(chart.interactive(bind_y=False).properties(height=225))


def build_feature_importance_chart(feat_imp: list[dict[str, Any]]) -> alt.Chart:
    top = feat_imp[:15]
    df = pd.DataFrame(top)
    df["Short"] = df["feature"].str.slice(0, 26)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3, color=SLATE, height=16)
        .encode(
            x=alt.X("gain_pct:Q", scale=alt.Scale(domain=[0, float(df["gain_pct"].max()) * 1.24]), title="Share of Total Gain (%)"),
            y=alt.Y("Short:N", sort="-x", title=None, axis=alt.Axis(labelLimit=185, labelOverlap=False)),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("gain_pct:Q", format=".2f", title="Gain %"),
            ],
        )
    )
    txt = (
        alt.Chart(df)
        .mark_text(align="left", dx=4, font="Consolas, monospace", fontSize=9.5, fontWeight="bold", color=MUTED)
        .encode(
            x="gain_pct:Q",
            y=alt.Y("Short:N", sort="-x"),
            text=alt.Text("gain_pct:Q", format=".1f"),
        )
    )
    return _base_chart_cfg((bars + txt).properties(height=345))


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def init_state(presets: dict[str, int], baselines: list[int]) -> None:
    defaults = {
        "nav_view": "monitor",
        "mon_source": "Train set",
        "mon_mtype": "All",
        "mon_idx": presets.get("bearing_fault", 0),
        "mon_preset": "bearing_fault" if presets else None,
        "mon_ctl_ver": 0,
        "mon_use_offsets": True,
        "mon_scope": "Envelope",
        "mon_max_hz": 320,
        "mon_show_orders": True,
        "mon_show_hum": True,
        "lab_base_idx": baselines[0] if baselines else 0,
        "lab_use_offsets": True,
        "lab_amp_1x": 0.0,
        "lab_amp_2x": 0.0,
        "lab_bearing": 0.0,
        "lab_loose": 0.0,
        "lab_noise": 0.0,
        "lab_scope": "FFT Spectrum",
        "lab_max_hz": 320,
        "lab_rpm_override": None,
        "batch_df": None,
        "batch_source_label": None,
        "mon_explain_open": False,
        "mon_explain_key": None,
        "prio_high_cut": 55,
        "prio_med_cut": 80,
        "prio_sev_cut": 0.70,
        "prio_p99_cnt": 2,
        "ui_lang": "en",
        "lab_cmp_mode": "Overlay",
        "cmp_preset": "Healthy vs Imbalance",
        "cmp_spec_mode": "FFT Spectrum",
        "sonify_pitch": 8.0,
        "sonify_repeats": 2,
        "sonify_shared": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _set_lab_scenario(a1: float, a2: float, brg: float, loose: float, noise: float) -> None:
    st.session_state["lab_amp_1x"] = a1
    st.session_state["lab_amp_2x"] = a2
    st.session_state["lab_bearing"] = brg
    st.session_state["lab_loose"] = loose
    st.session_state["lab_noise"] = noise


# ---------------------------------------------------------------------------
# Shared UI fragments
# ---------------------------------------------------------------------------
def render_diagnosis_header(pred_label: str, conf: float, truth_label: str | None = None, prefix: str = "") -> None:
    lang = cur_lang()
    color = fd_core.CLASS_COLORS[pred_label]
    bg = {
        "healthy": "#ECFDF5",
        "imbalance": "#FFFBEB",
        "misalignment": "#FFF7ED",
        "bearing_fault": "#FEF2F2",
        "looseness": "#FEF2F2",
    }.get(pred_label, "#F8FAFC")
    truth_html = ""
    if truth_label is not None:
        ok = truth_label == pred_label
        t_bg = "#DCFCE7" if ok else "#FEE2E2"
        t_fg = "#166534" if ok else "#991B1B"
        t_sym = "MATCH" if ok else f"TRUE: {FAULT_SHORT[truth_label].upper()}"
        truth_html = f'<span class="fd-truth-badge" style="background:{t_bg}; color:{t_fg};">{html.escape(t_sym)}</span>'
    prefix_html = f'<span class="fd-chip">{html.escape(prefix)}</span>' if prefix else ""
    act_lbl = "Action" if lang == "en" else "Tindakan"
    render_html(
        f"""
        <div class="fd-diag-box" style="background:{bg}; border-color:{color}44;">
            <div class="fd-diag-left">
                <span class="fd-led" style="background:{color}; box-shadow:0 0 0 3px {color}26;"></span>
                <span class="fd-diag-name" style="color:{color};">{html.escape(fd_core.CLASS_DISPLAY[pred_label].upper())}</span>
                {prefix_html}
            </div>
            <div class="fd-diag-right">
                {truth_html}
                <span class="fd-conf">{conf * 100:.1f}%</span>
            </div>
        </div>
        <div class="fd-cue">{html.escape(fd_phase3.fault_cue(pred_label, lang))} · <b>{act_lbl}:</b> {html.escape(fd_phase3.fault_action(pred_label, lang))}.</div>
        """
    )


def render_asset_status_strip(meta: dict[str, Any], pred_label: str, source_label: str) -> None:
    lang = cur_lang()
    st_lbl, st_fg, st_bg, st_bd = monitoring_status(pred_label, lang)
    mount_txt = "BRG HSG (DE-01)" if meta["sensor_mount"] == "bearing_housing" else "BASE (MB-01)"
    ds_ctx = (
        "TRAIN" if source_label == "Train set"
        else "TEST" if source_label == "Test set"
        else source_label.upper()
    )
    m_lbl = MACHINE_UI_REV.get(meta["machine_type"], str(meta["machine_type"])).upper()
    render_html(
        f"""
        <div class="fd-status-strip">
            <div class="fd-status-items">
                <span class="fd-status-tag">{html.escape(fd_phase3.t('lbl_asset_status', lang))}</span>
                <span class="fd-status-sep">|</span>
                <span class="fd-status-val">{html.escape(str(meta['id']))}</span>
                <span class="fd-status-sep">|</span>
                <span class="fd-status-val">{html.escape(m_lbl)}</span>
                <span class="fd-status-sep">|</span>
                <span class="fd-status-val">{float(meta['rpm']):,.0f} RPM</span>
                <span class="fd-status-sep">|</span>
                <span class="fd-status-val">{mount_txt}</span>
                <span class="fd-status-sep">|</span>
                <span class="fd-status-val" style="color:{fd_core.CLASS_COLORS[pred_label]};">{html.escape(fd_core.CLASS_DISPLAY[pred_label].upper())}</span>
                <span class="fd-status-pill" style="color:{st_fg}; background:{st_bg}; border-color:{st_bd};">{html.escape(st_lbl)}</span>
                <span class="fd-status-sep">|</span>
                <span class="fd-status-tag">{ds_ctx}</span>
            </div>
            <span class="fd-env-pill" title="Static competition dataset — not connected to a live factory SCADA feed">{html.escape(fd_phase3.t('lbl_demo_env', lang))}</span>
        </div>
        """
    )


def render_diagnostic_summary(meta: dict[str, Any], diag: dict[str, Any], pred_label: str, conf: float) -> None:
    lang = cur_lang()
    st_lbl, st_fg, st_bg, st_bd = monitoring_status(pred_label, lang)
    summary = build_diagnostic_summary(meta, diag, pred_label, conf)
    color = fd_core.CLASS_COLORS[pred_label]
    with st.container(border=True):
        render_html(
            f"""
            <div class="fd-card-head">
                <span class="fd-card-title">{html.escape(fd_phase3.t('card_diag_sum', lang))}</span>
                <span class="fd-status-pill" style="color:{st_fg}; background:{st_bg}; border-color:{st_bd};">{html.escape(st_lbl)}</span>
            </div>
            <div class="fd-summary-grid">
                <div class="fd-summary-cell" style="border-left-color:{color};">
                    <div class="fd-spec-label">{html.escape(fd_phase3.t('lbl_detected', lang))}</div>
                    <div class="fd-summary-main" style="color:{color};">{html.escape(summary['condition'])}</div>
                    <div class="fd-summary-sub">Model confidence: <span class="fd-mono">{html.escape(summary['confidence'])}</span></div>
                </div>
                <div class="fd-summary-cell">
                    <div class="fd-spec-label">{html.escape(fd_phase3.t('lbl_dominant', lang))}</div>
                    <div class="fd-summary-main">{html.escape(summary['dominant'])}</div>
                    <div class="fd-summary-sub">2,048 samples @ 2,048 Hz</div>
                </div>
                <div class="fd-summary-cell">
                    <div class="fd-spec-label">{html.escape(fd_phase3.t('lbl_evidence', lang))}</div>
                    <div class="fd-summary-sub" style="color:{INK}; margin-top:0.14rem;">{html.escape(summary['evidence'])}</div>
                </div>
                <div class="fd-summary-cell">
                    <div class="fd-spec-label">{html.escape(fd_phase3.t('lbl_action', lang))}</div>
                    <div class="fd-summary-main">{html.escape(fd_phase3.fault_action(pred_label, lang))}</div>
                    <div class="fd-summary-sub">{'Requires physical context' if lang == 'en' else 'Perlu konteks operasional'}</div>
                </div>
            </div>
            <div class="fd-summary-note">{html.escape(fd_phase3.t('lbl_conf_note', lang))}</div>
            """
        )


def render_health_and_priority(
    bundle: dict[str, Any],
    p_ens: np.ndarray,
    G_row: pd.DataFrame,
    healthy_ref: dict[str, Any] | None,
) -> None:
    if healthy_ref is None:
        return
    health = fd_phase2.compute_health_index(p_ens, bundle["classes"], G_row.iloc[0], healthy_ref)
    col_h, col_p = st.columns([1.15, 1.0], gap="medium")

    if health["score"] >= 80.0:
        h_fg, h_bg, h_bd = "#059669", "#ECFDF5", "#A7F3D0"
    elif health["score"] >= 55.0:
        h_fg, h_bg, h_bd = "#B45309", "#FFFBEB", "#FDE68A"
    else:
        h_fg, h_bg, h_bd = "#B91C1C", "#FEF2F2", "#FECACA"

    with col_h:
        with st.container(border=True):
            lang = cur_lang()
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('card_health', lang))}</span>
                    <span class="fd-status-pill" style="color:{h_fg}; background:{h_bg}; border-color:{h_bd};">{html.escape(health['band'])}</span>
                </div>
                <div style="display:flex; align-items:baseline; justify-content:space-between; gap:0.5rem;">
                    <div class="fd-health-score" style="color:{h_fg};">{health['score']:.1f} <span style="font-size:0.86rem; color:{SUBTLE}; font-weight:600;">/ 100</span></div>
                    <div class="fd-spec-label">Ref: {health['n_healthy_ref']:,} healthy train windows</div>
                </div>
                <div class="fd-health-bar-bg"><div class="fd-health-bar-fill" style="width:{health['score']:.1f}%; background:{h_fg};"></div></div>
                <div class="fd-stat-row" style="grid-template-columns:repeat(3,minmax(0,1fr)); padding-top:0.2rem; padding-bottom:0.3rem;">
                    <div class="fd-stat-item"><div class="fd-spec-label">Fault Severity</div><div class="fd-stat-val">−{health['fault_penalty']:.1f}</div><div class="fd-spec-label">max 48 pts</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Signal Dev (P90+)</div><div class="fd-stat-val">−{health['signal_penalty']:.1f}</div><div class="fd-spec-label">max 40 pts</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Harmonic Excess</div><div class="fd-stat-val">−{health['excess_penalty']:.1f}</div><div class="fd-spec-label">max 12 pts</div></div>
                </div>
                """
            )
            ind_rows_html = []
            for r in health["indicators"]:
                flag = f"<span style='color:#B91C1C;font-weight:700;'>▲ &gt;P99</span>" if r["above_p99"] else "OK"
                ind_rows_html.append(
                    f"<tr>"
                    f"<td>{html.escape(r['indicator'])}</td>"
                    f"<td class='num'>{r['value']:.2f}</td>"
                    f"<td class='num'>{r['healthy_p90']:.2f}</td>"
                    f"<td class='num'>−{r['penalty']:.1f}</td>"
                    f"<td class='num'>{flag}</td>"
                    f"</tr>"
                )
            render_html(
                f"""
                <div class="fd-table-wrap">
                    <table class="fd-clean-table">
                        <thead><tr><th>Indicator</th><th class="num">Actual</th><th class="num">H-P90</th><th class="num">Pen.</th><th class="num">Flag</th></tr></thead>
                        <tbody>{"".join(ind_rows_html)}</tbody>
                    </table>
                </div>
                <div class="fd-summary-note">{html.escape(fd_phase3.t('lbl_health_disc', cur_lang()))}</div>
                """
            )

    with col_p:
        with st.container(border=True):
            high_cut = float(st.session_state.get("prio_high_cut", 55))
            med_cut = float(st.session_state.get("prio_med_cut", 80))
            sev_cut = float(st.session_state.get("prio_sev_cut", 0.70))
            p99_cnt = int(st.session_state.get("prio_p99_cnt", 2))
            prio = fd_phase2.compute_maintenance_priority(
                health,
                p_ens,
                bundle["classes"],
                high_cutoff=high_cut,
                med_cutoff=med_cut,
                severe_prob_cutoff=sev_cut,
                p99_trigger_count=p99_cnt,
            )
            p_styles = {
                "Low": ("#059669", "#ECFDF5", "#A7F3D0"),
                "Medium": ("#B45309", "#FFFBEB", "#FDE68A"),
                "High": ("#B91C1C", "#FEF2F2", "#FECACA"),
            }
            pf, pb, pd_bd = p_styles[prio["priority"]]
            lang = cur_lang()
            prio_loc = fd_phase3.t(f"prio_{prio['priority'].lower()}", lang)
            reasons_html = "".join(f"<li>{html.escape(x)}</li>" for x in prio["reasons"])
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('card_priority', lang))}</span>
                    <span class="fd-status-pill" style="color:{pf}; background:{pb}; border-color:{pd_bd};">{html.escape(prio_loc.upper())}</span>
                </div>
                <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.25rem;">
                    <div class="fd-health-score" style="color:{pf}; font-size:1.3rem;">{html.escape(prio_loc)}</div>
                    <div class="fd-chip">Severe fault prob: {prio['severe_prob'] * 100:.1f}%</div>
                </div>
                <div class="fd-mini-head">Triggered Screening Rules</div>
                <ul class="fd-reason-list">{reasons_html}</ul>
                """
            )
            with st.expander("Configure priority thresholds", expanded=False):
                t1, t2 = st.columns(2)
                with t1:
                    st.slider("High if Index <", 25, 70, key="prio_high_cut")
                    st.slider("Severe fault prob ≥", 0.30, 0.95, step=0.05, key="prio_sev_cut")
                with t2:
                    st.slider("Medium if Index <", 60, 95, key="prio_med_cut")
                    st.slider("P99 flags trigger ≥", 1, 4, key="prio_p99_cnt")
            render_html(f'<div class="fd-summary-note">{html.escape(fd_phase3.t("lbl_prio_disc", cur_lang()))}</div>')


def render_explain_and_excess(
    bundle: dict[str, Any],
    meta: dict[str, Any],
    F_row: pd.DataFrame,
    G_row: pd.DataFrame,
    pred_label: str,
    source_key: str,
) -> None:
    asset_key = f"{source_key}_{meta['id']}"
    col_ex_btn, col_ex_cls, col_ex_hint = st.columns([1.25, 1.15, 2.3], vertical_alignment="bottom")
    with col_ex_btn:
        if st.button(fd_phase3.t("btn_explain", cur_lang()), key="btn_explain_diag", type="primary" if st.session_state["mon_explain_open"] else "secondary", width="stretch"):
            st.session_state["mon_explain_open"] = True
            st.session_state["mon_explain_key"] = asset_key
    with col_ex_cls:
        explain_cls_opts = [fd_core.CLASS_DISPLAY[c] for c in FAULT_ORDER]
        sel_cls_lbl = st.selectbox(
            "Target class to explain",
            explain_cls_opts,
            index=FAULT_ORDER.index(pred_label),
            key=f"ui_exp_cls_{asset_key}",
        )
        sel_cls = FAULT_ORDER[explain_cls_opts.index(sel_cls_lbl)]
    with col_ex_hint:
        render_html('<div class="fd-schema-note" style="padding-bottom:0.35rem;">Exact native TreeSHAP computed live on LightGBM &amp; XGBoost separately (no approximations).</div>')

    if st.session_state["mon_explain_open"]:
        with st.container(border=True):
            exp = fd_phase2.explain_single_prediction(G_row, bundle, target_class=sel_cls, top_k=8)
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">Diagnostic Explanation · {html.escape(str(meta['id']))}</span>
                    <span class="fd-chip">CLASS: {html.escape(fd_core.CLASS_DISPLAY[sel_cls].upper())}</span>
                </div>
                """
            )
            e1, e2 = st.columns(2, gap="medium")
            with e1:
                lgb_info = exp["lgb"]
                render_html(
                    f'<div class="fd-mini-head">LightGBM Native TreeSHAP · base={lgb_info["base_value"]:+.3f} · sum={lgb_info["margin_sum"]:+.3f} (err {lgb_info["additivity_error"]:.1e})</div>'
                )
                st.altair_chart(build_local_shap_chart(lgb_info["top"], "LGB"), width="stretch")
            with e2:
                xgb_info = exp["xgb"]
                render_html(
                    f'<div class="fd-mini-head">XGBoost Native TreeSHAP · base={xgb_info["base_value"]:+.3f} · sum={xgb_info["margin_sum"]:+.3f} (err {xgb_info["additivity_error"]:.1e})</div>'
                )
                st.altair_chart(build_local_shap_chart(xgb_info["top"], "XGB"), width="stretch")
            render_html(f'<div class="fd-summary-note">{html.escape(fd_phase3.t("lbl_explain_disc", cur_lang()))}</div>')

    # Excess features explanation (exact Ridge healthy baseline residuals from fd_core.py)
    with st.expander(fd_phase3.t("lbl_excess_exp", cur_lang()), expanded=False):
        ex_df = fd_phase2.compute_excess_breakdown(F_row, bundle["ridges"])
        ex_l, ex_r = st.columns([1.0, 1.35], gap="medium")
        with ex_l:
            render_html(
                f"""
                <div class="fd-formula-box">excess_j = observed_j − predicted_healthy_baseline_j</div>
                <div class="fd-cue" style="margin-bottom:0.35rem;">
                    High vibration amplitude alone does not prove a fault. <code>fd_core.py</code> fits 8 Ridge baselines on healthy machines conditioned on:
                    <b>8 (machine_type × motor_base)</b> indicators, <b>load_pct</b> &amp; <b>log(f1)</b> interactions, <b>6 spectral floors</b>, <b>age_years/10</b>, and <b>temperature_c/10</b>.
                </div>
                """
            )
            st.altair_chart(build_excess_comparison_chart(ex_df), width="stretch")
        with ex_r:
            rows_html = []
            for _, r in ex_df.iterrows():
                exc_col = "#B91C1C" if abs(r["excess"]) > 0.35 else INK
                rows_html.append(
                    f"<tr>"
                    f"<td><code>{html.escape(r['feature'])}</code></td>"
                    f"<td>{html.escape(r['conditioning'])}</td>"
                    f"<td class='num'>{r['observed']:.3f}</td>"
                    f"<td class='num'>{r['expected_healthy']:.3f}</td>"
                    f"<td class='num' style='color:{exc_col};'><b>{r['excess']:+.3f}</b></td>"
                    f"</tr>"
                )
            render_html(
                f"""
                <div class="fd-table-wrap">
                    <table class="fd-clean-table">
                        <thead><tr><th>Feature</th><th>Conditioning</th><th class="num">Observed</th><th class="num">Baseline</th><th class="num">Excess</th></tr></thead>
                        <tbody>{"".join(rows_html)}</tbody>
                    </table>
                </div>
                """
            )


def render_cloud_monitor_view(bundle: dict[str, Any]) -> None:
    """Dataset-independent Machine Monitor for Streamlit Community Cloud (Upload or Synthetic Demo)."""
    lang = cur_lang()
    bearing_list = bundle["bearings"]["bearing_model"].tolist()
    lead_txt = (
        "Unggah sinyal getaran .csv/.npy (2.048 sampel @ 2.048 Hz) atau coba gelombang demo sintetis dengan inferensi 642 fitur nyata."
        if lang == "id"
        else "Upload a .csv/.npy vibration signal (2,048 samples @ 2,048 Hz) or explore a clearly labeled synthetic demo waveform with real 642-feature inference."
    )
    render_html(f'<div class="fd-lead">{html.escape(lead_txt)}</div>')

    synth_sig, synth_meta = fd_inference.build_synthetic_demo_signal()
    custom_sig: np.ndarray | None = None
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.3, 2.5, 0.9], vertical_alignment="bottom")
        with c1:
            c_mode = st.selectbox(
                "Signal source" if lang == "en" else "Sumber sinyal",
                ["Synthetic Demo (not real data)", "Upload .npy / .csv"],
                key="ui_cloud_mon_src",
            )
        with c2:
            if c_mode == "Upload .npy / .csv":
                up = st.file_uploader("Upload vibration (2048 samples)", type=["npy", "csv"], label_visibility="collapsed", key="ui_cloud_mon_up")
                if up is not None:
                    arr, err = parse_uploaded_signals(up)
                    if err:
                        st.error(err)
                    elif arr is not None:
                        custom_sig = arr[0]
                        st.caption(f"Loaded {arr.shape[0]} signal(s) · {arr.shape[1]:,} samples @ {fd_core.FS:,} Hz (using #1).")
            else:
                st.caption("Deterministic synthetic baseline waveform — **NOT** real competition data.")
        with c3:
            use_off = st.toggle("Offsets (W)", value=st.session_state["mon_use_offsets"], key="ui_cloud_mon_off")
            st.session_state["mon_use_offsets"] = use_off

        if c_mode == "Upload .npy / .csv":
            tmpl = build_input_templates(synth_sig, synth_meta)
            d1, d2, d3 = st.columns(3)
            d1.download_button("Synthetic CSV Template", data=tmpl["vib_csv"], file_name="factory_doctor_synthetic_template.csv", mime="text/csv", width="stretch", key="dl_cloud_mon_csv")
            d2.download_button("Synthetic NPY Template", data=tmpl["vib_npy"], file_name="factory_doctor_synthetic_template.npy", mime="application/octet-stream", width="stretch", key="dl_cloud_mon_npy")
            d3.download_button("Metadata CSV Template", data=tmpl["meta_csv"], file_name="factory_doctor_metadata_template.csv", mime="text/csv", width="stretch", key="dl_cloud_mon_meta")

        render_html('<div class="fd-mini-head" style="border-top:1px solid #E5E9F0; padding-top:0.45rem;">Operating Metadata (Required for 642-Feature Pipeline)</div>')
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        mt_opts = list(MACHINE_UI.keys())
        mnt_opts = list(MOUNT_UI.keys())
        mt_val = MACHINE_UI[m1.selectbox("Machine", mt_opts, index=0, key="cm_mt")]
        brg_val = m2.selectbox("Bearing", bearing_list, index=0, key="cm_brg")
        mnt_val = MOUNT_UI[m3.selectbox("Mount", mnt_opts, index=0, key="cm_mnt")]
        rpm_val = float(m4.number_input("RPM", 600, 3800, 1500, 25, key="cm_rpm"))
        load_val = float(m5.number_input("Load %", 10, 100, 60, 5, key="cm_load"))
        temp_val = float(m6.number_input("Temp °C", 15.0, 95.0, 48.0, 1.0, key="cm_temp"))

    active_sig, base_meta = (
        (custom_sig, {**synth_meta, "id": "UPLOAD-01", "is_synthetic": False})
        if (c_mode == "Upload .npy / .csv" and custom_sig is not None)
        else fd_inference.build_synthetic_demo_signal(
            machine_type=mt_val, rpm=rpm_val, bearing_model=str(brg_val), load_pct=load_val, sensor_mount=mnt_val, temperature_c=temp_val
        )
    )
    meta = {
        **base_meta,
        "machine_type": mt_val,
        "bearing_model": str(brg_val),
        "sensor_mount": mnt_val,
        "rpm": rpm_val,
        "load_pct": load_val,
        "temperature_c": temp_val,
    }
    res = fd_inference.predict_machine(active_sig, meta, bundle, use_offsets=use_off)
    pred = res["pred"]
    diag = res["diag"]
    pred_label = res["predicted_class"]
    pred_idx = res["predicted_idx"]
    p_ens = pred["p_ens"][0]
    p_lgb = pred["p_lgb"][0]
    p_xgb = pred["p_xgb"][0]
    color = fd_core.CLASS_COLORS[pred_label]
    src_tag = "UPLOAD" if (c_mode == "Upload .npy / .csv" and custom_sig is not None) else "SYNTHETIC DEMO"

    render_asset_status_strip(meta, pred_label, src_tag)

    col_left, col_right = st.columns([1.08, 1.0], gap="medium")
    with col_left:
        with st.container(border=True):
            render_html(f'<div class="fd-card-head"><span class="fd-card-title">{html.escape(fd_phase3.t("card_schematic", lang))}</span><span class="fd-chip">{html.escape(str(meta["id"]))} · {html.escape(src_tag)}</span></div>')
            render_html(render_machine_svg(meta["machine_type"], pred_label, meta["sensor_mount"], float(meta["rpm"]), str(meta["id"]), uid="cmon", bearing_model=str(meta["bearing_model"])))
            b_row = bearing_row_for(bundle, str(meta["bearing_model"]))
            o1_amp = max(diag["order_amps"][1], 1e-6)
            render_html(
                f"""
                <div class="fd-spec-grid">
                    <div><div class="fd-spec-label">RPM</div><div class="fd-spec-val">{rpm_val:.0f}</div></div>
                    <div><div class="fd-spec-label">1X Freq</div><div class="fd-spec-val">{diag['f1']:.2f} Hz</div></div>
                    <div><div class="fd-spec-label">Load</div><div class="fd-spec-val">{load_val:.0f}%</div></div>
                    <div><div class="fd-spec-label">Bearing</div><div class="fd-spec-val">{html.escape(str(brg_val))}</div></div>
                    <div><div class="fd-spec-label">Temp</div><div class="fd-spec-val">{temp_val:.1f} °C</div></div>
                    <div><div class="fd-spec-label">Mount</div><div class="fd-spec-val">{'Housing' if mnt_val == 'bearing_housing' else 'Base'}</div></div>
                    <div><div class="fd-spec-label">2X / 1X</div><div class="fd-spec-val">{diag['order_amps'][2] / o1_amp:.2f}×</div></div>
                    <div><div class="fd-spec-label">3X / 1X</div><div class="fd-spec-val">{diag['order_amps'][3] / o1_amp:.2f}×</div></div>
                </div>
                <div class="fd-stat-row">
                    <div class="fd-stat-item"><div class="fd-spec-label">RMS</div><div class="fd-stat-val">{diag['rms']:.3f} g</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Crest</div><div class="fd-stat-val">{diag['crest']:.2f}</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Kurtosis</div><div class="fd-stat-val">{diag['kurt']:.2f}</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">BP Kurt</div><div class="fd-stat-val">{diag['bp_kurt']:.2f}</div></div>
                </div>
                <div class="fd-ref-note">
                    <b>Sensor:</b> <code>ACCEL-01</code> · BPFO order {float(b_row['bpfo_order']):.2f}× · BPFI order {float(b_row['bpfi_order']):.2f}×
                </div>
                """
            )
    with col_right:
        with st.container(border=True):
            mode_tag = "ENS + W" if use_off else "ENS RAW"
            render_html(f'<div class="fd-card-head"><span class="fd-card-title">{html.escape(fd_phase3.t("card_diag", lang))}</span><span class="fd-chip">{mode_tag}</span></div>')
            render_diagnosis_header(pred_label, float(p_ens[pred_idx]))
            render_html('<div class="fd-mini-head">Class Probability · Bar: Ensemble &nbsp; ◆ LightGBM &nbsp; ○ XGBoost</div>')
            st.altair_chart(build_prob_chart(p_lgb, p_xgb, p_ens, bundle["classes"], pred_label), width="stretch")
            render_html('<div class="fd-mini-head">Harmonic Amplitudes (1X–6X)</div>')
            st.altair_chart(build_harmonic_chart(diag["order_amps"], color), width="stretch")
            render_html(
                f"""
                <div class="fd-freq-list">
                    <div><div class="fd-spec-label">BPFO</div><div class="fd-spec-val">{diag['bpfo_hz']:.1f} Hz</div></div>
                    <div><div class="fd-spec-label">BPFI</div><div class="fd-spec-val">{diag['bpfi_hz']:.1f} Hz</div></div>
                    <div><div class="fd-spec-label">2×BSF</div><div class="fd-spec-val">{diag['bsf2_hz']:.1f} Hz</div></div>
                </div>
                """
            )

    render_diagnostic_summary(meta, diag, pred_label, float(p_ens[pred_idx]))

    href_cloud = get_healthy_reference()
    if href_cloud is not None:
        render_health_and_priority(bundle, p_ens, res["G_row"], href_cloud)
    else:
        with st.container(border=True):
            render_html(f'<div class="fd-card-head"><span class="fd-card-title">{html.escape(fd_phase3.t("card_health", lang))} &amp; {html.escape(fd_phase3.t("card_priority", lang))}</span><span class="fd-chip">DATASET REQUIRED</span></div>')
            st.info(
                "Empirical healthy reference quantiles (`data/healthy_ref.json` or `train_machines.csv` / `F_train.pkl`) are not available. "
                "Health Index & Maintenance Priority are withheld in Cloud Upload Mode rather than using fabricated thresholds."
            )

    render_explain_and_excess(bundle, meta, res["F_row"], res["G_row"], pred_label, src_tag)

    with st.container(border=True):
        scope = st.session_state.get("ui_cmon_scope") or "Envelope"
        render_html(f'<div class="fd-card-head"><span class="fd-card-title">{html.escape(fd_phase3.t("card_scope", lang))}</span><span class="fd-chip">{html.escape(str(meta["id"]))} · {rpm_val:.0f} RPM · {html.escape(scope)}</span></div>')
        sm1, sm2 = st.columns([2.4, 1.0], vertical_alignment="bottom")
        with sm1:
            chosen_sc = st.segmented_control("View", ["Waveform", "FFT Spectrum", "Envelope"], default="Envelope", key="ui_cmon_scope", width="stretch")
            scope = chosen_sc or "Envelope"
        with sm2:
            m_hz = st.selectbox("Max Hz", [200, 320, 500, 1024], index=1, key="ui_cmon_hz", disabled=(scope == "Waveform"))
        if scope == "Waveform":
            st.altair_chart(build_waveform_chart(diag["t"], diag["sig"], color), width="stretch")
        elif scope == "FFT Spectrum":
            st.altair_chart(build_fft_chart(diag["freqs"], diag["fft_amp"], diag["f1"], color, max_hz=int(m_hz)), width="stretch")
        else:
            st.altair_chart(build_envelope_chart(diag["freqs"], diag["env_amp"], diag, color, max_hz=min(int(m_hz), 600)), width="stretch")


def render_monitor_view(bundle: dict[str, Any], ds: dict[str, Any], presets: dict[str, int]) -> None:
    if not ds.get("available", True):
        render_cloud_monitor_view(bundle)
        return
    lang = cur_lang()
    render_html(f'<div class="fd-lead">{html.escape(fd_phase3.t("mon_lead", lang))}</div>')

    # Top control card (versioned widget keys guarantee clean sync on preset/Random/Open Monitor)
    ver = int(st.session_state["mon_ctl_ver"])
    with st.container(border=True):
        c_src, c_mt, c_id, c_off = st.columns([1.0, 1.15, 2.35, 1.05], vertical_alignment="bottom")
        with c_src:
            src = st.selectbox(
                "Dataset",
                ["Train set", "Test set"],
                index=0 if st.session_state["mon_source"] == "Train set" else 1,
                key=f"ui_mon_src_{ver}",
            )
            if src != st.session_state["mon_source"]:
                st.session_state["mon_source"] = src
                st.session_state["mon_preset"] = None
                st.session_state["mon_idx"] = 0
                st.session_state["mon_ctl_ver"] = ver + 1
                st.rerun()

        df_active = ds["train_df"] if src == "Train set" else ds["test_df"]
        mt_options = ["All"] + fd_core.MACHINE_TYPES
        with c_mt:
            mt_sel = st.selectbox(
                "Machine type",
                mt_options,
                index=mt_options.index(st.session_state["mon_mtype"]) if st.session_state["mon_mtype"] in mt_options else 0,
                key=f"ui_mon_mt_{ver}",
            )
            if mt_sel != st.session_state["mon_mtype"]:
                st.session_state["mon_mtype"] = mt_sel
                st.session_state["mon_preset"] = None
                filt = df_active if mt_sel == "All" else df_active[df_active["machine_type"] == mt_sel]
                st.session_state["mon_idx"] = int(filt.index[0])
                st.session_state["mon_ctl_ver"] = ver + 1
                st.rerun()

        filt_df = df_active if mt_sel == "All" else df_active[df_active["machine_type"] == mt_sel]
        avail_idxs = filt_df.index.tolist()
        if st.session_state["mon_idx"] not in avail_idxs:
            avail_idxs = [st.session_state["mon_idx"]] + [i for i in avail_idxs[:249]]
        else:
            cur = st.session_state["mon_idx"]
            subset = avail_idxs[:250]
            if cur not in subset:
                subset = [cur] + subset[:249]
            avail_idxs = subset

        opt_labels = [
            f"{df_active.at[i, 'id']} · {df_active.at[i, 'machine_type']} · {int(df_active.at[i, 'rpm'])} rpm"
            for i in avail_idxs
        ]
        cur_pos = avail_idxs.index(st.session_state["mon_idx"])
        with c_id:
            chosen_lbl = st.selectbox("Asset ID (first 250 matching)", opt_labels, index=cur_pos, key=f"ui_mon_id_{ver}")
            chosen_idx = avail_idxs[opt_labels.index(chosen_lbl)]
            if chosen_idx != st.session_state["mon_idx"]:
                st.session_state["mon_idx"] = chosen_idx
                st.session_state["mon_preset"] = None
                st.rerun()

        with c_off:
            use_off = st.toggle("Offsets (W)", value=st.session_state["mon_use_offsets"], key="ui_mon_off", help="Apply competition macro-F1 class log-odds offsets.")
            st.session_state["mon_use_offsets"] = use_off

        # Neat equal-width preset button bar
        p_cols = st.columns(6)
        for col, cls in zip(p_cols, FAULT_ORDER):
            is_active = st.session_state["mon_source"] == "Train set" and st.session_state["mon_idx"] == presets[cls]
            if col.button(
                FAULT_SHORT[cls],
                key=f"preset_{cls}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["mon_source"] = "Train set"
                st.session_state["mon_mtype"] = "All"
                st.session_state["mon_idx"] = presets[cls]
                st.session_state["mon_preset"] = cls
                st.session_state["mon_ctl_ver"] = ver + 1
                st.rerun()
        if p_cols[5].button(fd_phase3.t("btn_random", lang), key="preset_random", type="secondary", width="stretch"):
            rng = np.random.default_rng()
            pool = df_active if mt_sel == "All" else df_active[df_active["machine_type"] == mt_sel]
            st.session_state["mon_idx"] = int(rng.choice(pool.index.values))
            st.session_state["mon_preset"] = None
            st.session_state["mon_ctl_ver"] = ver + 1
            st.rerun()

    # Score selected machine
    res = score_dataset_row(st.session_state["mon_source"], st.session_state["mon_idx"], st.session_state["mon_use_offsets"])
    meta = res["meta"]
    pred = res["pred"]
    diag = res["diag"]
    pred_label = pred["pred_label"][0]
    pred_idx = int(pred["pred_idx"][0])
    p_ens = pred["p_ens"][0]
    p_lgb = pred["p_lgb"][0]
    p_xgb = pred["p_xgb"][0]
    color = fd_core.CLASS_COLORS[pred_label]
    truth = meta.get("label") if st.session_state["mon_source"] == "Train set" else None

    # Compact Asset Status Strip (explicit DEMO ENVIRONMENT badge)
    render_asset_status_strip(meta, pred_label, st.session_state["mon_source"])

    # Balanced 2-column HMI workspace
    col_left, col_right = st.columns([1.08, 1.0], gap="medium")
    with col_left:
        with st.container(border=True):
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('card_schematic', lang))}</span>
                    <span class="fd-chip">{html.escape(str(meta['id']))} · BRG {html.escape(str(meta['bearing_model']))}</span>
                </div>
                """
            )
            render_html(
                render_machine_svg(
                    meta["machine_type"],
                    pred_label,
                    meta["sensor_mount"],
                    float(meta["rpm"]),
                    str(meta["id"]),
                    uid="mon",
                    bearing_model=str(meta["bearing_model"]),
                )
            )
            b_row = bearing_row_for(bundle, str(meta["bearing_model"]))
            o1_amp = max(diag["order_amps"][1], 1e-6)
            r_21 = diag["order_amps"][2] / o1_amp
            r_31 = diag["order_amps"][3] / o1_amp
            r_46 = sum(diag["order_amps"][o] for o in (4, 5, 6)) / o1_amp
            render_html(
                f"""
                <div class="fd-spec-grid">
                    <div><div class="fd-spec-label">RPM</div><div class="fd-spec-val">{float(meta['rpm']):.0f}</div></div>
                    <div><div class="fd-spec-label">1X Freq</div><div class="fd-spec-val">{diag['f1']:.2f} Hz</div></div>
                    <div><div class="fd-spec-label">Load</div><div class="fd-spec-val">{float(meta['load_pct']):.0f}%</div></div>
                    <div><div class="fd-spec-label">Power</div><div class="fd-spec-val">{float(meta['power_kw']):.1f} kW</div></div>
                    <div><div class="fd-spec-label">Bearing</div><div class="fd-spec-val">{html.escape(str(meta['bearing_model']))}</div></div>
                    <div><div class="fd-spec-label">Temp</div><div class="fd-spec-val">{float(meta['temperature_c']):.1f} °C</div></div>
                    <div><div class="fd-spec-label">Age</div><div class="fd-spec-val">{float(meta['age_years']):.1f} yr</div></div>
                    <div><div class="fd-spec-label">Mount</div><div class="fd-spec-val">{'Housing' if meta['sensor_mount'] == 'bearing_housing' else 'Base'}</div></div>
                </div>
                <div class="fd-stat-row">
                    <div class="fd-stat-item"><div class="fd-spec-label">RMS</div><div class="fd-stat-val">{diag['rms']:.3f} g</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Crest</div><div class="fd-stat-val">{diag['crest']:.2f}</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Kurtosis</div><div class="fd-stat-val">{diag['kurt']:.2f}</div></div>
                    <div class="fd-stat-item"><div class="fd-spec-label">BP Kurt</div><div class="fd-stat-val">{diag['bp_kurt']:.2f}</div></div>
                </div>
                <div class="fd-mini-head" style="border-top:1px solid #E5E9F0; padding-top:0.5rem; margin-top:0.15rem;">Order Ratios &amp; Bearing Orders ({html.escape(str(meta['bearing_model']))})</div>
                <div class="fd-spec-grid" style="border-bottom:none; padding-top:0.3rem; padding-bottom:0.2rem;">
                    <div><div class="fd-spec-label">2X / 1X</div><div class="fd-spec-val">{r_21:.2f}×</div></div>
                    <div><div class="fd-spec-label">3X / 1X</div><div class="fd-spec-val">{r_31:.2f}×</div></div>
                    <div><div class="fd-spec-label">4–6X / 1X</div><div class="fd-spec-val">{r_46:.2f}×</div></div>
                    <div><div class="fd-spec-label">Peak</div><div class="fd-spec-val">{diag['peak']:.3f} g</div></div>
                    <div><div class="fd-spec-label">BPFO Ord</div><div class="fd-spec-val">{float(b_row['bpfo_order']):.2f}×</div></div>
                    <div><div class="fd-spec-label">BPFI Ord</div><div class="fd-spec-val">{float(b_row['bpfi_order']):.2f}×</div></div>
                    <div><div class="fd-spec-label">BSF Ord</div><div class="fd-spec-val">{float(b_row['bsf_order']):.2f}×</div></div>
                    <div><div class="fd-spec-label">FTF Ord</div><div class="fd-spec-val">{float(b_row['ftf_order']):.3f}×</div></div>
                </div>
                <div class="fd-ref-note">
                    <b>Sensor:</b> <code>ACCEL-01</code> at {html.escape(fd_core.MOUNT_LABELS[meta['sensor_mount']])} ({'DE-01' if meta['sensor_mount'] == 'bearing_housing' else 'MB-01'}) · Hover CAD parts for IDs.
                </div>
                """
            )

    with col_right:
        with st.container(border=True):
            mode_tag = "ENS + W" if st.session_state["mon_use_offsets"] else "ENS RAW"
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('card_diag', lang))}</span>
                    <span class="fd-chip">{mode_tag}</span>
                </div>
                """
            )
            render_diagnosis_header(pred_label, float(p_ens[pred_idx]), truth_label=truth)
            render_html('<div class="fd-mini-head">Class Probability · Bar: Ensemble &nbsp; ◆ LightGBM &nbsp; ○ XGBoost</div>')
            st.altair_chart(build_prob_chart(p_lgb, p_xgb, p_ens, bundle["classes"], pred_label), width="stretch")
            render_html('<div class="fd-mini-head">Harmonic Amplitudes (1X–6X)</div>')
            st.altair_chart(build_harmonic_chart(diag["order_amps"], color), width="stretch")
            render_html(
                f"""
                <div class="fd-freq-list">
                    <div><div class="fd-spec-label">BPFO</div><div class="fd-spec-val">{diag['bpfo_hz']:.1f} Hz</div></div>
                    <div><div class="fd-spec-label">BPFI</div><div class="fd-spec-val">{diag['bpfi_hz']:.1f} Hz</div></div>
                    <div><div class="fd-spec-label">2×BSF</div><div class="fd-spec-val">{diag['bsf2_hz']:.1f} Hz</div></div>
                </div>
                """
            )

    # Factual Diagnostic Summary panel (real calculated indicators only)
    render_diagnostic_summary(meta, diag, pred_label, float(p_ens[pred_idx]))

    # Phase 3: Compact Healthy vs Selected Asset Sonified Vibration Playback
    _s_suffix = "Ref Sehat vs Aset Terpilih" if cur_lang() == "id" else "Healthy Ref vs Selected Asset"
    with st.expander(f"{fd_phase3.t('lab_sonify_card', cur_lang())} — {_s_suffix}", expanded=False):
        lang = cur_lang()
        render_html(f'<div class="fd-audio-note">{html.escape(fd_phase3.t("lab_sonify_disc", lang))}</div>')
        ms1, ms2, ms3 = st.columns([1.0, 1.0, 1.2], vertical_alignment="bottom")
        with ms1:
            m_pitch = st.selectbox("Pitch shift", [4.0, 8.0, 12.0], index=1, format_func=lambda v: f"{v:.0f}×", key="mon_sonify_pitch")
        with ms2:
            m_rep = st.selectbox("Min clip length", [2, 3, 4], index=0, format_func=lambda v: f"{v} s", key="mon_sonify_rep")
        with ms3:
            m_shared = st.toggle("Shared loudness scale", value=False, key="mon_sonify_shared")
        h_ref_idx = presets["healthy"]
        h_ref_sig = np.asarray(ds["train_vib"][h_ref_idx], dtype=np.float32)
        h_ref_id = str(ds["train_df"].at[h_ref_idx, "id"])
        a_h, a_cur = fd_phase3.sonify_pair(h_ref_sig, res["sig"], pitch_shift=float(m_pitch), repeats=int(m_rep), shared_scale=bool(m_shared))
        ap1, ap2 = st.columns(2, gap="medium")
        with ap1:
            st.caption(f"Healthy Ref · {h_ref_id} ({a_h['duration_s']:.1f} s · dom {a_h['dom_audible_hz']:.0f} Hz · {a_h['rms_out_dbfs']:.1f} dBFS)")
            st.audio(a_h["wav_bytes"], format="audio/wav")
        with ap2:
            st.caption(f"Selected · {meta['id']} · {fd_core.CLASS_DISPLAY[pred_label]} ({a_cur['duration_s']:.1f} s · dom {a_cur['dom_audible_hz']:.0f} Hz · {a_cur['rms_out_dbfs']:.1f} dBFS)")
            st.audio(a_cur["wav_bytes"], format="audio/wav")

    # Phase 2: Transparent Rule-Based Health Index & Maintenance Priority
    render_health_and_priority(bundle, p_ens, res["G_row"], get_healthy_reference())

    # Phase 2: On-demand Native TreeSHAP Explainability & Ridge Excess Baseline Breakdown
    render_explain_and_excess(bundle, meta, res["F_row"], res["G_row"], pred_label, st.session_state["mon_source"])

    # Full-width Signal Scope
    with st.container(border=True):
        scope = st.session_state.get("ui_mon_scope") or st.session_state["mon_scope"]
        render_html(
            f"""
            <div class="fd-card-head">
                <span class="fd-card-title">{html.escape(fd_phase3.t('card_scope', lang))}</span>
                <span class="fd-chip">{html.escape(str(meta['id']))} · {float(meta['rpm']):.0f} RPM · {html.escape(scope)}</span>
            </div>
            """
        )
        s_mode, s_hz, s_t1, s_t2 = st.columns([2.4, 0.9, 0.7, 0.7], vertical_alignment="bottom")
        with s_mode:
            scope_opts = ["Waveform", "FFT Spectrum", "Envelope"]
            chosen_scope = st.segmented_control(
                "View",
                scope_opts,
                default=st.session_state["mon_scope"],
                key="ui_mon_scope",
                width="stretch",
            )
            if chosen_scope:
                st.session_state["mon_scope"] = chosen_scope
        with s_hz:
            max_hz = st.selectbox("Max Hz", [200, 320, 500, 1024], index=1, key="ui_mon_hz", disabled=(st.session_state["mon_scope"] == "Waveform"))
        with s_t1:
            show_ord = st.toggle("Orders", value=True, key="ui_mon_ord", disabled=(st.session_state["mon_scope"] != "FFT Spectrum"))
        with s_t2:
            show_hum = st.toggle("50/100Hz", value=True, key="ui_mon_hum", disabled=(st.session_state["mon_scope"] != "FFT Spectrum"))

        scope = st.session_state["mon_scope"]
        if scope == "Waveform":
            st.altair_chart(build_waveform_chart(diag["t"], diag["sig"], color), width="stretch")
        elif scope == "FFT Spectrum":
            st.altair_chart(
                build_fft_chart(diag["freqs"], diag["fft_amp"], diag["f1"], color, max_hz=int(max_hz), show_orders=show_ord, show_hum=show_hum),
                width="stretch",
            )
        else:
            st.altair_chart(
                build_envelope_chart(diag["freqs"], diag["env_amp"], diag, color, max_hz=min(int(max_hz), 600)),
                width="stretch",
            )


def _render_asset_comparison_panel(bundle: dict[str, Any], ds: dict[str, Any]) -> None:
    """Interactive two-asset comparison panel inside Fault Injection Lab."""
    lang = cur_lang()
    if not ds.get("available", True):
        with st.container(border=True):
            render_html(f'<div class="fd-card-head"><span class="fd-card-title">{html.escape(fd_phase3.t("lab_asset_cmp", lang))}</span><span class="fd-chip">DATASET REQUIRED</span></div>')
            st.info("Preset comparisons between competition assets require `data/train_machines.csv` and `data/train_vibration.npy`, which are excluded from the public repository.")
        return
    train_df = ds["train_df"]
    with st.container(border=True):
        render_html(
            f"""
            <div class="fd-card-head">
                <span class="fd-card-title">{html.escape(fd_phase3.t('lab_asset_cmp', lang))}</span>
                <span class="fd-chip">REAL PIPELINE</span>
            </div>
            """
        )
        cmp_presets = [
            "Healthy vs Imbalance",
            "Healthy vs Bearing",
            "Pump vs Fan",
            "Housing vs Base",
            "Low vs High RPM",
            "Custom",
        ]
        c_pr, c_sp = st.columns([1.45, 1.1], vertical_alignment="bottom")
        with c_pr:
            chosen_pr = st.selectbox("Comparison preset", cmp_presets, key="cmp_preset")
        with c_sp:
            cmp_spec = st.segmented_control("Spectrum overlay", ["FFT Spectrum", "Envelope"], key="cmp_spec_mode", width="stretch")
            if not cmp_spec:
                cmp_spec = "FFT Spectrum"

        # Resolve Asset A & Asset B indices deterministically from real Train set rows
        if chosen_pr == "Healthy vs Imbalance":
            idx_a = int(train_df.index[train_df["label"] == "healthy"][0])
            idx_b = int(train_df.index[train_df["label"] == "imbalance"][0])
        elif chosen_pr == "Healthy vs Bearing":
            idx_a = int(train_df.index[train_df["label"] == "healthy"][0])
            idx_b = int(train_df.index[train_df["label"] == "bearing_fault"][0])
        elif chosen_pr == "Pump vs Fan":
            idx_a = int(train_df.index[train_df["machine_type"] == "pump"][0])
            idx_b = int(train_df.index[train_df["machine_type"] == "fan"][0])
        elif chosen_pr == "Housing vs Base":
            idx_a = int(train_df.index[(train_df["label"] == "bearing_fault") & (train_df["sensor_mount"] == "bearing_housing")][0])
            idx_b = int(train_df.index[(train_df["label"] == "bearing_fault") & (train_df["sensor_mount"] == "motor_base")][0])
        elif chosen_pr == "Low vs High RPM":
            idx_a = int(train_df["rpm"].idxmin())
            idx_b = int(train_df["rpm"].idxmax())
        else:
            pool_idxs = list(range(min(150, len(train_df))))
            pool_lbls = [
                f"{train_df.at[i, 'id']} · {train_df.at[i, 'machine_type']} · {train_df.at[i, 'label']} · {int(train_df.at[i, 'rpm'])} rpm"
                for i in pool_idxs
            ]
            ca, cb = st.columns(2)
            with ca:
                la = st.selectbox("Asset A (Train set)", pool_lbls, index=0, key="cmp_custom_a")
                idx_a = pool_idxs[pool_lbls.index(la)]
            with cb:
                lb = st.selectbox("Asset B (Train set)", pool_lbls, index=min(1, len(pool_lbls) - 1), key="cmp_custom_b")
                idx_b = pool_idxs[pool_lbls.index(lb)]

        res_a = score_dataset_row("Train set", idx_a, True)
        res_b = score_dataset_row("Train set", idx_b, True)
        cmp_out = fd_phase3.compare_two_assets(res_a, res_b)

        if cmp_out["meta_diffs"]:
            diff_txt = " · ".join(cmp_out["meta_diffs"])
            render_html(f'<div class="fd-meta-diff"><b>Metadata differences:</b> {html.escape(diff_txt)} — interpret signal deltas with operating context in mind.</div>')
        else:
            render_html('<div class="fd-meta-diff" style="border-left-color:#059669;"><b>Matched metadata:</b> machine type, bearing, mount, RPM, and load are aligned.</div>')

        cc1, cc2 = st.columns([1.0, 1.2], gap="medium")
        with cc1:
            render_html('<div class="fd-mini-head">Ensemble Class Probability (A vs B)</div>')
            st.altair_chart(build_asset_compare_prob_chart(res_a, res_b, bundle["classes"]), width="stretch")
        with cc2:
            render_html(f'<div class="fd-mini-head">{html.escape(cmp_spec)} Overlay (A vs B)</div>')
            st.altair_chart(build_asset_compare_spec_chart(res_a, res_b, cmp_spec, max_hz=320), width="stretch")

        st.dataframe(cmp_out["table"], width="stretch", hide_index=True, height=260)


def render_lab_view(bundle: dict[str, Any], ds: dict[str, Any], baselines: list[int]) -> None:
    lang = cur_lang()
    render_html(f'<div class="fd-lead">{html.escape(fd_phase3.t("lab_lead", lang))}</div>')

    has_ds = bool(ds.get("available", True))
    train_df = ds["train_df"]
    train_vib = ds["train_vib"]
    bearing_list = bundle["bearings"]["bearing_model"].tolist()
    synth_sig, synth_meta = fd_inference.build_synthetic_demo_signal()

    # Source selection strip
    with st.container(border=True):
        l_src, l_pick, l_off = st.columns([1.25, 2.8, 0.95], vertical_alignment="bottom")
        src_options = ["Healthy asset", "Upload .npy / .csv"] if has_ds else ["Synthetic Demo Baseline", "Upload .npy / .csv"]
        with l_src:
            src_mode = st.selectbox("Baseline source", src_options, key="ui_lab_src")
        custom_sig = None
        if src_mode == "Healthy asset":
            base_labels = [
                f"{train_df.at[i, 'id']} · {train_df.at[i, 'machine_type']} · {int(train_df.at[i, 'rpm'])} rpm · {train_df.at[i, 'bearing_model']}"
                for i in baselines
            ]
            cur_pos = baselines.index(st.session_state["lab_base_idx"]) if st.session_state["lab_base_idx"] in baselines else 0
            with l_pick:
                b_lbl = st.selectbox("Healthy baseline", base_labels, index=cur_pos, key="ui_lab_base")
                b_idx = baselines[base_labels.index(b_lbl)]
                st.session_state["lab_base_idx"] = b_idx
            base_meta = train_df.iloc[b_idx].to_dict()
            base_sig = np.asarray(train_vib[b_idx], dtype=np.float32)
        elif src_mode == "Synthetic Demo Baseline":
            with l_pick:
                st.caption("Deterministic synthetic waveform (**NOT** competition data) — adjust sliders below to inject faults.")
            base_meta = dict(synth_meta)
            base_sig = synth_sig
        else:
            with l_pick:
                up = st.file_uploader("Vibration file (1D or N×2048)", type=["npy", "csv"], label_visibility="collapsed", key="ui_lab_up")
            if up is not None:
                arr, err = parse_uploaded_signals(up)
                if err:
                    st.error(err)
                elif arr is not None:
                    custom_sig = arr[0]
                    st.caption(f"Loaded {arr.shape[0]} signal(s) · {arr.shape[1]:,} samples @ {fd_core.FS:,} Hz (using signal #1).")
            if has_ds:
                base_meta = train_df.iloc[baselines[0]].to_dict()
                base_sig = custom_sig if custom_sig is not None else np.asarray(train_vib[baselines[0]], dtype=np.float32)
            else:
                base_meta = dict(synth_meta)
                base_sig = custom_sig if custom_sig is not None else synth_sig
            base_meta["id"] = "UPLOAD-01" if custom_sig is not None else ("DEMO-BASE" if has_ds else "SYNTH-DEMO-01")
        with l_off:
            use_off = st.toggle("Offsets (W)", value=st.session_state["lab_use_offsets"], key="ui_lab_off")
            st.session_state["lab_use_offsets"] = use_off

        if src_mode == "Upload .npy / .csv":
            tmpl_meta = train_df.iloc[baselines[0]].to_dict() if has_ds else synth_meta
            tmpl_sig = train_vib[baselines[0]] if has_ds else synth_sig
            tmpl = build_input_templates(tmpl_sig, tmpl_meta)
            prefix_nm = "factory_doctor" if has_ds else "factory_doctor_synthetic"
            render_html(
                '<div class="fd-schema-note">'
                '<b>Input Templates &amp; Schema:</b> 2,048 samples @ 2,048 Hz (1.0 s) · '
                '<code>.npy</code> shape <code>(2048,)</code> or <code>(N, 2048)</code> float32, '
                '<code>.csv</code> 2,048 numeric values (single column or N×2,048) · max 5 MB · NaN/Inf rejected.'
                '</div>'
            )
            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                "Download Vibration CSV",
                data=tmpl["vib_csv"],
                file_name=f"{prefix_nm}_vibration_template.csv",
                mime="text/csv",
                width="stretch",
                key="dl_tpl_vib_csv",
            )
            dl2.download_button(
                "Download Vibration NPY",
                data=tmpl["vib_npy"],
                file_name=f"{prefix_nm}_vibration_template.npy",
                mime="application/octet-stream",
                width="stretch",
                key="dl_tpl_vib_npy",
            )
            dl3.download_button(
                "Download Metadata CSV",
                data=tmpl["meta_csv"],
                file_name=f"{prefix_nm}_metadata_template.csv",
                mime="text/csv",
                width="stretch",
                key="dl_tpl_meta_csv",
            )

    col_ctrl, col_live = st.columns([0.96, 1.12], gap="medium")
    with col_ctrl:
        with st.container(border=True):
            render_html(f'<div class="fd-card-head"><span class="fd-card-title">{html.escape(fd_phase3.t("lab_controls", lang))}</span><span class="fd-chip">REAL-TIME</span></div>')
            scenarios = [
                ("Healthy", "Healthy Base", (0.0, 0.0, 0.0, 0.0, 0.0)),
                ("1X", "Imbalance 1X", (1.2, 0.0, 0.0, 0.0, 0.0)),
                ("2X", "Misalign 2X", (0.0, 1.0, 0.0, 0.0, 0.0)),
                ("Bearing", "Bearing Fault", (0.0, 0.0, 1.1, 0.0, 0.0)),
                ("Loose", "Looseness", (0.0, 0.0, 0.0, 0.85, 0.0)),
            ]
            cur_vals = (
                round(float(st.session_state["lab_amp_1x"]), 2),
                round(float(st.session_state["lab_amp_2x"]), 2),
                round(float(st.session_state["lab_bearing"]), 2),
                round(float(st.session_state["lab_loose"]), 2),
                round(float(st.session_state["lab_noise"]), 2),
            )
            matched_preset = False
            b_row1 = st.columns(3)
            b_row2 = st.columns(3)
            btn_slots = list(b_row1) + list(b_row2)
            for col, (lbl, disp_lbl, vals) in zip(btn_slots[:5], scenarios):
                is_sc = cur_vals == vals
                matched_preset = matched_preset or is_sc
                if col.button(disp_lbl, key=f"lab_sc_{lbl}", type="primary" if is_sc else "secondary", width="stretch"):
                    _set_lab_scenario(*vals)
                    st.rerun()
            btn_slots[5].button("Custom", key="lab_sc_Custom", type="primary" if not matched_preset else "secondary", disabled=True, width="stretch")

            s1, s2 = st.columns(2)
            with s1:
                a1 = st.slider("1X Unbalance (g)", 0.0, 2.5, step=0.05, key="lab_amp_1x")
                brg = st.slider("Bearing impact (g)", 0.0, 2.5, step=0.05, key="lab_bearing")
                noise = st.slider("Sensor noise (g)", 0.0, 1.0, step=0.02, key="lab_noise")
            with s2:
                a2 = st.slider("2X/3X Misalign (g)", 0.0, 2.5, step=0.05, key="lab_amp_2x")
                loose = st.slider("Looseness (g)", 0.0, 1.8, step=0.05, key="lab_loose")

            render_html('<div class="fd-mini-head" style="border-top:1px solid #E5E9F0; padding-top:0.55rem;">Operating Conditions</div>')
            mt_ui_opts = list(MACHINE_UI.keys())
            mnt_ui_opts = list(MOUNT_UI.keys())
            o1, o2, o3 = st.columns(3)
            with o1:
                mtype_lbl = st.selectbox("Machine", mt_ui_opts, index=mt_ui_opts.index(MACHINE_UI_REV[base_meta["machine_type"]]), key=f"lab_mt_{base_meta['id']}")
                mtype = MACHINE_UI[mtype_lbl]
                brg_model = st.selectbox("Bearing", bearing_list, index=bearing_list.index(str(base_meta["bearing_model"])), key=f"lab_brg_{base_meta['id']}")
            with o2:
                rpm = st.number_input("RPM", min_value=600, max_value=3800, value=int(round(float(base_meta["rpm"]))), step=25, key=f"lab_rpm_{base_meta['id']}")
                mount_lbl = st.selectbox("Mount", mnt_ui_opts, index=mnt_ui_opts.index(MOUNT_UI_REV[base_meta["sensor_mount"]]), key=f"lab_mnt_{base_meta['id']}")
                mount = MOUNT_UI[mount_lbl]
            with o3:
                load_pct = st.number_input("Load %", min_value=10, max_value=100, value=int(round(float(base_meta["load_pct"]))), step=5, key=f"lab_load_{base_meta['id']}")
                temp_c = st.number_input("Temp °C", min_value=15.0, max_value=95.0, value=float(base_meta["temperature_c"]), step=1.0, key=f"lab_tmp_{base_meta['id']}")

    eff_meta = {
        "id": base_meta["id"],
        "machine_type": mtype,
        "rpm": float(rpm),
        "load_pct": float(load_pct),
        "power_kw": float(base_meta["power_kw"]),
        "bearing_model": str(brg_model),
        "sensor_mount": mount,
        "age_years": float(base_meta["age_years"]),
        "temperature_c": float(temp_c),
    }
    b_row = bearing_row_for(bundle, str(brg_model))
    inj_sig = fd_core.apply_fault_injection(
        base_sig,
        rpm=float(rpm),
        bearing_row=b_row,
        amp_1x=float(a1),
        amp_2x=float(a2),
        bearing_imp=float(brg),
        looseness_harm=float(loose),
        extra_noise=float(noise),
    )

    base_pred = fd_core.predict_single_signal(base_sig, eff_meta, bundle, use_offsets=use_off)
    inj_pred = fd_core.predict_single_signal(inj_sig, eff_meta, bundle, use_offsets=use_off)
    base_diag = fd_core.compute_signal_diagnostics(base_sig, float(rpm), b_row)
    inj_diag = fd_core.compute_signal_diagnostics(inj_sig, float(rpm), b_row)

    b_lbl_cls = base_pred["pred_label"][0]
    i_lbl_cls = inj_pred["pred_label"][0]
    i_idx = int(inj_pred["pred_idx"][0])
    i_color = fd_core.CLASS_COLORS[i_lbl_cls]

    with col_live:
        with st.container(border=True):
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('lab_response', lang))}</span>
                    <span class="fd-chip">BASE: {html.escape(FAULT_SHORT[b_lbl_cls].upper())}</span>
                </div>
                """
            )
            render_html(
                render_machine_svg(
                    mtype,
                    i_lbl_cls,
                    mount,
                    float(rpm),
                    str(eff_meta["id"]),
                    uid="lab",
                    bearing_model=str(brg_model),
                )
            )
            render_diagnosis_header(i_lbl_cls, float(inj_pred["p_ens"][0][i_idx]))
            render_html('<div class="fd-mini-head">Class Probability · Bar: Ensemble &nbsp; ◆ LightGBM &nbsp; ○ XGBoost</div>')
            st.altair_chart(
                build_prob_chart(inj_pred["p_lgb"][0], inj_pred["p_xgb"][0], inj_pred["p_ens"][0], bundle["classes"], i_lbl_cls),
                width="stretch",
            )
            d_rms = inj_diag["rms"] - base_diag["rms"]
            d_crest = inj_diag["crest"] - base_diag["crest"]
            d_kurt = inj_diag["kurt"] - base_diag["kurt"]
            d_bpk = inj_diag["bp_kurt"] - base_diag["bp_kurt"]

            def _d_fmt(val: float, unit: str = "") -> str:
                col_txt = "#DC2626" if val > 0.15 else ("#059669" if val < -0.15 else SUBTLE)
                return f'<div class="fd-stat-delta" style="color:{col_txt};">{val:+.2f}{unit} vs base</div>'

            render_html(
                f"""
                <div class="fd-stat-row lab-tight">
                    <div class="fd-stat-item"><div class="fd-spec-label">RMS</div><div class="fd-stat-val">{inj_diag['rms']:.3f} g</div>{_d_fmt(d_rms, ' g')}</div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Crest</div><div class="fd-stat-val">{inj_diag['crest']:.2f}</div>{_d_fmt(d_crest)}</div>
                    <div class="fd-stat-item"><div class="fd-spec-label">Kurtosis</div><div class="fd-stat-val">{inj_diag['kurt']:.2f}</div>{_d_fmt(d_kurt)}</div>
                    <div class="fd-stat-item"><div class="fd-spec-label">BP Kurt</div><div class="fd-stat-val">{inj_diag['bp_kurt']:.2f}</div>{_d_fmt(d_bpk)}</div>
                </div>
                """
            )

    # Full-width Baseline vs Injected comparison (Overlay / Side-by-Side / Difference View)
    diff_data = fd_phase3.compute_signal_difference(base_diag, inj_diag)
    with st.container(border=True):
        sc = st.session_state.get("ui_lab_scope") or st.session_state["lab_scope"]
        cmp_mode = st.session_state.get("lab_cmp_mode") or "Overlay"
        render_html(
            f"""
            <div class="fd-card-head">
                <span class="fd-card-title">{html.escape(fd_phase3.t('lab_compare_card', lang))}</span>
                <span class="fd-chip">{html.escape(str(eff_meta['id']))} · {float(rpm):.0f} RPM · {html.escape(sc)} · {html.escape(cmp_mode)}</span>
            </div>
            """
        )
        c_m, c_dm, c_h = st.columns([2.0, 1.8, 0.85], vertical_alignment="bottom")
        with c_m:
            lab_scope = st.segmented_control(
                "Compare",
                ["FFT Spectrum", "Envelope", "Waveform"],
                key="ui_lab_scope",
                width="stretch",
            )
            if lab_scope:
                st.session_state["lab_scope"] = lab_scope
        with c_dm:
            lab_cmp = st.segmented_control(
                "Display mode",
                ["Overlay", "Side-by-Side", "Difference"],
                key="lab_cmp_mode",
                width="stretch",
            )
            if not lab_cmp:
                lab_cmp = "Overlay"
        with c_h:
            l_hz = st.selectbox("Max Hz", [200, 320, 500, 1024], index=1, key="ui_lab_hz", disabled=(st.session_state["lab_scope"] == "Waveform"))

        sc = st.session_state["lab_scope"]
        if lab_cmp == "Difference":
            st.altair_chart(build_diff_chart(diff_data, sc, int(l_hz), i_color), width="stretch")
        elif lab_cmp == "Side-by-Side":
            sb1, sb2 = st.columns(2, gap="medium")
            with sb1:
                render_html('<div class="fd-mini-head">Baseline Signal</div>')
                if sc == "Waveform":
                    st.altair_chart(build_waveform_chart(base_diag["t"], base_diag["sig"], "#475569"), width="stretch")
                elif sc == "FFT Spectrum":
                    st.altair_chart(build_fft_chart(base_diag["freqs"], base_diag["fft_amp"], base_diag["f1"], "#475569", max_hz=int(l_hz)), width="stretch")
                else:
                    st.altair_chart(build_envelope_chart(base_diag["freqs"], base_diag["env_amp"], base_diag, "#475569", max_hz=min(int(l_hz), 600)), width="stretch")
            with sb2:
                render_html('<div class="fd-mini-head">Injected Signal</div>')
                if sc == "Waveform":
                    st.altair_chart(build_waveform_chart(inj_diag["t"], inj_diag["sig"], i_color), width="stretch")
                elif sc == "FFT Spectrum":
                    st.altair_chart(build_fft_chart(inj_diag["freqs"], inj_diag["fft_amp"], inj_diag["f1"], i_color, max_hz=int(l_hz)), width="stretch")
                else:
                    st.altair_chart(build_envelope_chart(inj_diag["freqs"], inj_diag["env_amp"], inj_diag, i_color, max_hz=min(int(l_hz), 600)), width="stretch")
        else:
            if sc == "Waveform":
                st.altair_chart(build_waveform_chart(inj_diag["t"], inj_diag["sig"], i_color, base_sig=base_diag["sig"]), width="stretch")
            elif sc == "FFT Spectrum":
                st.altair_chart(
                    build_fft_chart(inj_diag["freqs"], inj_diag["fft_amp"], inj_diag["f1"], i_color, max_hz=int(l_hz), base_amp=base_diag["fft_amp"]),
                    width="stretch",
                )
            else:
                st.altair_chart(
                    build_envelope_chart(inj_diag["freqs"], inj_diag["env_amp"], inj_diag, i_color, max_hz=min(int(l_hz), 600), base_env=base_diag["env_amp"]),
                    width="stretch",
                )

        # Exact Baseline vs Injected Indicator Delta Table
        with st.expander(fd_phase3.t("lab_diff_table", lang), expanded=(lab_cmp == "Difference")):
            d_rows = []
            for _, r in diff_data["summary"].iterrows():
                d_col = "#B91C1C" if r["Delta"] > 0.08 else ("#059669" if r["Delta"] < -0.08 else SUBTLE)
                d_rows.append(
                    f"<tr><td>{html.escape(r['Indicator'])}</td>"
                    f"<td class='num'>{r['Baseline']:.4f}</td>"
                    f"<td class='num'>{r['Injected']:.4f}</td>"
                    f"<td class='num' style='color:{d_col};'><b>{r['Delta']:+.4f}</b></td></tr>"
                )
            render_html(
                f"""
                <div class="fd-table-wrap">
                    <table class="fd-clean-table">
                        <thead><tr><th>Indicator</th><th class="num">Baseline</th><th class="num">Injected</th><th class="num">Delta (Inj−Base)</th></tr></thead>
                        <tbody>{"".join(d_rows)}</tbody>
                    </table>
                </div>
                """
            )

    # Phase 3: Vibration Sonification (Transformed Audio — Healthy/Baseline vs Injected/Fault)
    with st.container(border=True):
        render_html(
            f"""
            <div class="fd-card-head">
                <span class="fd-card-title">{html.escape(fd_phase3.t('lab_sonify_card', lang))}</span>
                <span class="fd-chip">TRANSFORMED WAV · NOT ACTUAL SOUND</span>
            </div>
            <div class="fd-audio-note">{html.escape(fd_phase3.t('lab_sonify_disc', lang))}</div>
            """
        )
        sc1, sc2, sc3 = st.columns([1.0, 1.0, 1.3], vertical_alignment="bottom")
        with sc1:
            pitch_s = st.selectbox("Pitch shift (audible)", [4.0, 8.0, 12.0], format_func=lambda v: f"{v:.0f}×", key="sonify_pitch")
        with sc2:
            rep_s = st.selectbox("Min clip length", [2, 3, 4], format_func=lambda v: f"{v} s", key="sonify_repeats")
        with sc3:
            shared_s = st.toggle("Shared loudness scale (compare volume)", key="sonify_shared")

        a_base, a_inj = fd_phase3.sonify_pair(
            base_sig,
            inj_sig,
            pitch_shift=float(pitch_s),
            repeats=int(rep_s),
            shared_scale=bool(shared_s),
        )
        au1, au2 = st.columns(2, gap="medium")
        with au1:
            st.caption(f"Baseline ({fd_core.CLASS_DISPLAY[b_lbl_cls]}) · {a_base['duration_s']:.1f} s · dom {a_base['dom_audible_hz']:.0f} Hz · {a_base['rms_out_dbfs']:.1f} dBFS")
            st.audio(a_base["wav_bytes"], format="audio/wav")
        with au2:
            st.caption(f"Injected ({fd_core.CLASS_DISPLAY[i_lbl_cls]}) · {a_inj['duration_s']:.1f} s · dom {a_inj['dom_audible_hz']:.0f} Hz · {a_inj['rms_out_dbfs']:.1f} dBFS")
            st.audio(a_inj["wav_bytes"], format="audio/wav")
        render_html(f'<div class="fd-summary-note">Method: {html.escape(a_inj["method_label"])} · Norm: {html.escape(a_inj["norm_mode"])}</div>')

    # Phase 3: Real Two-Asset Comparison
    _render_asset_comparison_panel(bundle, ds)


def _run_batch_scan(bundle: dict[str, Any], ds: dict[str, Any], source: str, n_rows: int, seed: int) -> pd.DataFrame:
    df = ds["train_df"] if source == "Train set" else ds["test_df"]
    F_cache = ds["F_train"] if source == "Train set" else ds["F_test"]
    vib = ds["train_vib"] if source == "Train set" else ds["test_vib"]
    rng = np.random.default_rng(seed)
    n_pick = min(n_rows, len(df))
    idxs = np.sort(rng.choice(len(df), size=n_pick, replace=False))
    sub = df.iloc[idxs].reset_index(drop=True)
    F_sub = F_cache.iloc[idxs].reset_index(drop=True) if F_cache is not None else None
    vib_sub = vib[idxs] if F_sub is None else None

    pred = fd_inference.score_batch_chunked(
        vib_sub,
        sub,
        bundle,
        F_cache=F_sub,
        chunk_size=50,
        use_offsets=True,
    )
    p_lgb_cls = pred["p_lgb"].argmax(axis=1)
    p_xgb_cls = pred["p_xgb"].argmax(axis=1)
    conf = pred["p_ens"].max(axis=1)
    G_compact = pred["health_features"]

    # Phase 2: transparent Health Index & Priority for every scanned asset
    h_ref = get_healthy_reference()
    h_scores: list[float | None] = []
    priorities: list[str] = []
    for k in range(len(sub)):
        if h_ref is not None:
            hi = fd_phase2.compute_health_index(pred["p_ens"][k], bundle["classes"], G_compact.iloc[k], h_ref)
            pr = fd_phase2.compute_maintenance_priority(hi, pred["p_ens"][k], bundle["classes"])
            h_scores.append(hi["score"])
            priorities.append(pr["priority"])
        else:
            h_scores.append(None)
            priorities.append("—")

    out = pd.DataFrame(
        {
            "row_idx": idxs,
            "Asset ID": sub["id"].values,
            "Machine": sub["machine_type"].values,
            "RPM": sub["rpm"].astype(int).values,
            "Bearing": sub["bearing_model"].values,
            "Mount": np.where(sub["sensor_mount"].values == "bearing_housing", "Housing", "Base"),
            "Predicted": [FAULT_SHORT[c] for c in pred["pred_label"]],
            "pred_raw": pred["pred_label"],
            "Confidence": np.round(conf * 100.0, 1),
            "Health Index": h_scores,
            "Priority": priorities,
            "Agree": np.where(p_lgb_cls == p_xgb_cls, "LGB=XGB", "Split"),
            "Action": [FAULT_ACTION[c] for c in pred["pred_label"]],
        }
    )
    if source == "Train set" and "label" in sub.columns:
        out["Actual"] = [FAULT_SHORT[c] for c in sub["label"].values]
        out["Status"] = np.where(sub["label"].values == np.array(pred["pred_label"]), "Match", "Miss")
    return out


def _render_local_fleet_screener(bundle: dict[str, Any], ds: dict[str, Any], lang: str) -> None:
    """Full local-dataset Fleet Batch Screener with Health Index, Priority & Open Monitor."""
    with st.container(border=True):
        if st.session_state["batch_df"] is None:
            init_src = st.session_state.get("ui_batch_src") or "Test set"
            init_n = int(st.session_state.get("ui_batch_n") or 100)
            st.session_state["batch_df"] = _run_batch_scan(bundle, ds, init_src, init_n, seed=2026)
            st.session_state["batch_source_label"] = init_src
        prev_src = st.session_state.get("batch_source_label") or "Test set"
        prev_n = len(st.session_state["batch_df"])
        render_html(
            f'<div class="fd-card-head">'
            f'<span class="fd-card-title">{html.escape(fd_phase3.t("batch_screener", lang))}</span>'
            f'<span class="fd-chip">ACTIVE: {html.escape(prev_src.upper())} · {prev_n} ROWS</span>'
            f'</div>'
        )
        b_src, b_n, b_btn, b_dl = st.columns([1.2, 0.9, 1.1, 1.0], vertical_alignment="bottom")
        with b_src:
            batch_src = st.selectbox("Source", ["Test set", "Train set"], key="ui_batch_src")
        with b_n:
            n_pick = st.selectbox("Sample size", [50, 100, 250], index=1, key="ui_batch_n")
        with b_btn:
            run_scan = st.button(fd_phase3.t("batch_btn_scan", lang), type="primary", width="stretch", key="btn_scan_fleet")
        if run_scan or st.session_state["batch_df"] is None:
            seed = int(np.random.default_rng().integers(1, 99999)) if run_scan else 2026
            st.session_state["batch_df"] = _run_batch_scan(bundle, ds, batch_src, int(n_pick), seed=seed)
            st.session_state["batch_source_label"] = batch_src
            if run_scan:
                st.rerun()
        elif batch_src != st.session_state["batch_source_label"]:
            st.caption(
                f"Showing previously scanned **{st.session_state['batch_source_label']}** batch. "
                f"Click **{fd_phase3.t('batch_btn_scan', lang)}** to scan **{batch_src}**."
            )

        bdf: pd.DataFrame = st.session_state["batch_df"]
        csv_bytes = bdf.drop(columns=["row_idx", "pred_raw"]).to_csv(index=False).encode("utf-8")
        with b_dl:
            st.download_button(
                fd_phase3.t("batch_btn_export", lang),
                data=csv_bytes,
                file_name=f"factory_doctor_batch_{len(bdf)}.csv",
                mime="text/csv",
                width="stretch",
            )

        cells = []
        tot = max(len(bdf), 1)
        for cls in FAULT_ORDER:
            cnt = int((bdf["pred_raw"] == cls).sum())
            c_col = fd_core.CLASS_COLORS[cls]
            cells.append(
                f'<div class="fd-fleet-cell" style="border-top-color:{c_col};">'
                f'<div class="fd-spec-label">{html.escape(FAULT_SHORT[cls])}</div>'
                f'<div class="fd-stat-val">{cnt} <span style="font-size:0.72rem;color:{SUBTLE};font-weight:600;">({100.0 * cnt / tot:.0f}%)</span></div>'
                '</div>'
            )
        render_html(f'<div class="fd-fleet-grid">{"".join(cells)}</div>')

        if "Priority" in bdf.columns:
            p_cells = []
            for p_lvl, p_col in (("Low", "#059669"), ("Medium", "#B45309"), ("High", "#B91C1C")):
                pc = int((bdf["Priority"] == p_lvl).sum())
                p_cells.append(
                    f'<div class="fd-prio-cell" style="border-left-color:{p_col};">'
                    f'<span class="fd-spec-label">{p_lvl} Priority</span> · '
                    f'<span class="fd-stat-val">{pc}</span> '
                    f'<span style="font-size:0.72rem;color:{SUBTLE};font-weight:600;">({100.0 * pc / tot:.0f}%)</span>'
                    '</div>'
                )
            render_html(f'<div class="fd-prio-grid">{"".join(p_cells)}</div>')

        f1, f2, f_pr, f3, f4 = st.columns([0.95, 1.0, 0.9, 1.65, 0.95], vertical_alignment="bottom")
        with f1:
            mt_f = st.selectbox("Filter type", ["All"] + fd_core.MACHINE_TYPES, key="ui_bf_mt")
        with f2:
            pf_opts = ["All"] + [FAULT_SHORT[c] for c in FAULT_ORDER]
            pr_f = st.selectbox("Filter prediction", pf_opts, key="ui_bf_pr")
        with f_pr:
            prio_f = st.selectbox("Priority", ["All", "High", "Medium", "Low"], key="ui_bf_prio")

        show_df = bdf.copy()
        if mt_f != "All":
            show_df = show_df[show_df["Machine"] == mt_f]
        if pr_f != "All":
            show_df = show_df[show_df["Predicted"] == pr_f]
        if prio_f != "All" and "Priority" in show_df.columns:
            show_df = show_df[show_df["Priority"] == prio_f]

        insp_opts = [f"{r['Asset ID']} · {r['Predicted']} ({r['Confidence']:.1f}%)" for _, r in show_df.head(100).iterrows()]
        with f3:
            chosen_insp = st.selectbox("Send to Monitor", insp_opts if insp_opts else ["—"], key="ui_bf_insp", disabled=not insp_opts)
        with f4:
            if st.button(fd_phase3.t("batch_btn_open", lang), width="stretch", disabled=not insp_opts, key="btn_open_mon"):
                pos = insp_opts.index(chosen_insp)
                row_sel = show_df.iloc[pos]
                st.session_state["mon_source"] = st.session_state["batch_source_label"]
                st.session_state["mon_mtype"] = "All"
                st.session_state["mon_idx"] = int(row_sel["row_idx"])
                st.session_state["mon_preset"] = None
                st.session_state["mon_ctl_ver"] = int(st.session_state["mon_ctl_ver"]) + 1
                st.session_state["nav_view"] = "monitor"
                st.rerun()

        disp_cols = [c for c in show_df.columns if c not in ("row_idx", "pred_raw")]
        render_html(
            f'<div class="fd-mini-head" style="margin-top:0.8rem; padding-top:0.42rem; border-top:1px solid #E5E9F0;">'
            f'Scanned Results · {html.escape(str(st.session_state["batch_source_label"]))} · {len(show_df)} matching'
            f'</div>'
        )
        st.dataframe(
            show_df[disp_cols],
            width="stretch",
            hide_index=True,
            height=250,
            column_config={
                "Confidence": st.column_config.ProgressColumn("Confidence %", format="%.1f%%", min_value=0, max_value=100),
                "RPM": st.column_config.NumberColumn("RPM", format="%d"),
            },
        )


def render_batch_view(bundle: dict[str, Any], ds: dict[str, Any]) -> None:
    lang = cur_lang()
    render_html(f'<div class="fd-lead">{html.escape(fd_phase3.t("batch_lead", lang))}</div>')

    if not ds.get("available", True):
        # Cloud Upload Mode: score user-uploaded (N, 2048) batch files with real pipeline
        with st.container(border=True):
            render_html(f'<div class="fd-card-head"><span class="fd-card-title">{html.escape(fd_phase3.t("batch_screener", lang))}</span><span class="fd-chip">CLOUD UPLOAD MODE</span></div>')
            st.caption("Upload a `.npy` `(N, 2048)` or `.csv` batch (max 5 MB). Raw competition datasets are excluded from the public repository.")
            b_up = st.file_uploader("Upload vibration batch (.npy / .csv)", type=["npy", "csv"], key="ui_cloud_batch_up")
            bm1, bm2, bm3, bm4 = st.columns(4)
            bearing_list = bundle["bearings"]["bearing_model"].tolist()
            b_mt = MACHINE_UI[bm1.selectbox("Assumed machine", list(MACHINE_UI.keys()), key="cb_mt")]
            b_brg = str(bm2.selectbox("Assumed bearing", bearing_list, key="cb_brg"))
            b_mnt = MOUNT_UI[bm3.selectbox("Assumed mount", list(MOUNT_UI.keys()), key="cb_mnt")]
            b_rpm = float(bm4.number_input("Assumed RPM", 600, 3800, 1500, 25, key="cb_rpm"))
            if b_up is not None:
                arr, err = parse_uploaded_signals(b_up)
                if err:
                    st.error(err)
                elif arr is not None:
                    meta_df = pd.DataFrame(
                        [
                            {
                                "id": f"UP-{i + 1:03d}",
                                "machine_type": b_mt,
                                "rpm": b_rpm,
                                "load_pct": 60.0,
                                "power_kw": 22.0,
                                "bearing_model": b_brg,
                                "sensor_mount": b_mnt,
                                "age_years": 3.0,
                                "temperature_c": 48.0,
                            }
                            for i in range(arr.shape[0])
                        ]
                    )
                    res_b = fd_inference.score_batch_chunked(arr, meta_df, bundle, chunk_size=50, use_offsets=True)
                    conf = res_b["p_ens"].max(axis=1)
                    out_df = pd.DataFrame(
                        {
                            "Asset ID": meta_df["id"],
                            "Predicted": [FAULT_SHORT[c] for c in res_b["pred_label"]],
                            "Confidence %": np.round(conf * 100.0, 1),
                            "Agree": np.where(res_b["p_lgb"].argmax(axis=1) == res_b["p_xgb"].argmax(axis=1), "LGB=XGB", "Split"),
                        }
                    )
                    st.dataframe(out_df, width="stretch", hide_index=True)
                    st.download_button(
                        fd_phase3.t("batch_btn_export", lang),
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="factory_doctor_uploaded_batch.csv",
                        mime="text/csv",
                    )
    else:
        _render_local_fleet_screener(bundle, ds, lang)

    # Model health & validation panel
    cv = bundle["cv_metrics"]
    col_cv, col_imp = st.columns([1.05, 1.0], gap="medium")
    with col_cv:
        with st.container(border=True):
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('batch_oof_card', lang))}</span>
                    <span class="fd-chip">{cv['n_train']:,} TRAIN · {cv['n_features']} FEATS</span>
                </div>
                <div class="fd-cv-grid">
                    <div class="fd-cv-cell"><div class="fd-spec-label">LGB Raw</div><div class="fd-stat-val">{cv['lgb_raw_f1']:.4f}</div></div>
                    <div class="fd-cv-cell"><div class="fd-spec-label">XGB Raw</div><div class="fd-stat-val">{cv['xgb_raw_f1']:.4f}</div></div>
                    <div class="fd-cv-cell"><div class="fd-spec-label">ENS Raw</div><div class="fd-stat-val">{cv['ens_raw_f1']:.4f}</div></div>
                    <div class="fd-cv-cell" style="border-color:{ACCENT};"><div class="fd-spec-label" style="color:{ACCENT};">ENS + W</div><div class="fd-stat-val" style="color:{ACCENT};">{cv['ens_off_f1']:.4f}</div></div>
                </div>
                """
            )
            st.altair_chart(build_confusion_chart(bundle["confusion"], bundle["classes"]), width="stretch")
            # Compact per-class metrics table
            rows_html = []
            for cls in FAULT_ORDER:
                m = cv["per_class_off"][cls]
                c_col = fd_core.CLASS_COLORS[cls]
                rows_html.append(
                    f"<tr>"
                    f"<td><span style='display:inline-block;width:7px;height:7px;border-radius:50%;background:{c_col};margin-right:6px;'></span>{html.escape(fd_core.CLASS_DISPLAY[cls])}</td>"
                    f"<td class='num'>{m['precision']:.3f}</td>"
                    f"<td class='num'>{m['recall']:.3f}</td>"
                    f"<td class='num'><b>{m['f1']:.3f}</b></td>"
                    f"<td class='num'>{m['support']:,}</td>"
                    f"</tr>"
                )
            render_html(
                f"""
                <div class="fd-table-wrap">
                    <table class="fd-clean-table">
                        <thead><tr><th>Class (with W)</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Support</th></tr></thead>
                        <tbody>{"".join(rows_html)}</tbody>
                    </table>
                </div>
                """
            )

    with col_imp:
        with st.container(border=True):
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('batch_imp_card', lang))}</span>
                    <span class="fd-chip">LIGHTGBM FULL</span>
                </div>
                """
            )
            st.altair_chart(build_feature_importance_chart(bundle["feature_importance"]), width="stretch")
            # Summarize top-20 feature families live (shared classifier from fd_phase2)
            fam_totals = {"Orders & Harmonics": 0.0, "Envelope & Bearing": 0.0, "Healthy Ridge Excess": 0.0, "Time / Spectral / Other": 0.0}
            for item in bundle["feature_importance"]:
                fam_totals[fd_phase2.feature_family(item["feature"])] += float(item["gain_pct"])
            fam_rows = "".join(
                f"<tr><td>{html.escape(k)}</td><td class='num'><b>{v:.1f}%</b></td></tr>"
                for k, v in sorted(fam_totals.items(), key=lambda kv: -kv[1])
            )
            render_html(
                f"""
                <div class="fd-mini-head" style="border-top:1px solid #E5E9F0; padding-top:0.45rem; margin-top:0.1rem;">Top-20 Gain by Signal Family</div>
                <div class="fd-table-wrap">
                    <table class="fd-clean-table">
                        <thead><tr><th>Family</th><th class="num">Top-20 Gain</th></tr></thead>
                        <tbody>{fam_rows}</tbody>
                    </table>
                </div>
                <div class="fd-cue" style="padding-top:0.45rem; margin-top:0.15rem;">
                    <b>642 features</b> = 634 physics/envelope/burst features + 8 Ridge <code>excess_*</code> baselines removing healthy load/RPM harmonics.
                </div>
                """
            )

    # Phase 2: Ensemble Calibration (W Log-Odds Offset) Explanation
    with st.container(border=True):
        render_html(
            f"""
            <div class="fd-card-head">
                <span class="fd-card-title">{html.escape(fd_phase3.t('batch_w_card', lang))}</span>
                <span class="fd-chip">OOF MACRO-F1: {cv['ens_raw_f1']:.4f} → {cv['ens_off_f1']:.4f} ({cv['ens_off_f1'] - cv['ens_raw_f1']:+.4f})</span>
            </div>
            """
        )
        w_l, w_r = st.columns([1.05, 1.2], gap="medium")
        with w_l:
            render_html(
                """
                <div class="fd-formula-box">
                    p_ens = 0.5 × (p_lgb + p_xgb)<br>
                    pred  = argmax( log(p_ens + 1e-9) + W )
                </div>
                """
            )
            st.altair_chart(build_offset_f1_chart(cv), width="stretch")
        with w_r:
            off_map = {c: float(bundle["offsets"][i]) for i, c in enumerate(bundle["classes"])}
            w_rows = []
            for cls in FAULT_ORDER:
                mr = cv["per_class_raw"][cls]
                mo = cv["per_class_off"][cls]
                df1 = mo["f1"] - mr["f1"]
                drec = mo["recall"] - mr["recall"]
                w_rows.append(
                    f"<tr>"
                    f"<td>{html.escape(fd_core.CLASS_DISPLAY[cls])}</td>"
                    f"<td class='num'><b>{off_map[cls]:+.2f}</b></td>"
                    f"<td class='num'>{mr['recall']:.3f} → {mo['recall']:.3f} ({drec:+.3f})</td>"
                    f"<td class='num'>{mr['f1']:.3f} → {mo['f1']:.3f} ({df1:+.3f})</td>"
                    f"</tr>"
                )
            render_html(
                f"""
                <div class="fd-table-wrap">
                    <table class="fd-clean-table">
                        <thead><tr><th>Class</th><th class="num">W</th><th class="num">OOF Recall (Raw → +W)</th><th class="num">OOF F1 (Raw → +W)</th></tr></thead>
                        <tbody>{"".join(w_rows)}</tbody>
                    </table>
                </div>
                <div class="fd-summary-note">{html.escape(fd_phase2.OFFSET_DISCLAIMER)}</div>
                """
            )

    # Phase 2: Model Failure Analysis & Validation Transparency (verified 5-fold OOF only)
    oof_rep = get_oof_failure_report()
    with st.container(border=True):
        if oof_rep is None:
            render_html(
                """
                <div class="fd-card-head">
                    <span class="fd-card-title">Model Failure Analysis</span>
                    <span class="fd-chip">OOF CACHE MISSING</span>
                </div>
                """
            )
            st.info("Verified 5-fold OOF predictions cache (`experiments/cache/oof_v5_predictions.npz`) not found. Failure analysis is withheld rather than substituting in-sample predictions.")
        else:
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">{html.escape(fd_phase3.t('batch_fail_card', lang))}</span>
                    <span class="fd-chip">{oof_rep['n_errors_off']} ERRORS / {oof_rep['n_total']:,} ({100.0 * oof_rep['n_errors_off'] / oof_rep['n_total']:.2f}%)</span>
                </div>
                """
            )
            hm1, hm2 = st.columns(2, gap="medium")
            with hm1:
                render_html('<div class="fd-mini-head">Subgroup Recall (%) · True Class × Sensor Mount (with W)</div>')
                st.altair_chart(build_subgroup_recall_heatmap(oof_rep["heat_mount"], "sensor_mount", "Sensor Mount"), width="stretch")
            with hm2:
                render_html('<div class="fd-mini-head">Subgroup Recall (%) · True Class × Machine Type (with W)</div>')
                st.altair_chart(build_subgroup_recall_heatmap(oof_rep["heat_mtype"], "machine_type", "Machine Type"), width="stretch")

            # Subgroup error rate breakdown tabs
            sg_tabs = st.tabs(["By Mount", "By Machine Type", "By Bearing", "By RPM", "By Load"])
            sg_specs = [
                (sg_tabs[0], oof_rep["by_mount"], "sensor_mount"),
                (sg_tabs[1], oof_rep["by_mtype"], "machine_type"),
                (sg_tabs[2], oof_rep["by_bearing"], "bearing_model"),
                (sg_tabs[3], oof_rep["by_rpm"], "rpm_bin"),
                (sg_tabs[4], oof_rep["by_load"], "load_bin"),
            ]
            for tab, tdf, key_col in sg_specs:
                with tab:
                    disp = tdf.copy()
                    disp["Accuracy Raw"] = (disp["acc_raw"] * 100.0).round(2)
                    disp["Accuracy +W"] = (disp["acc_off"] * 100.0).round(2)
                    disp["Error Rate +W %"] = disp["err_rate_off_pct"].round(2)
                    st.dataframe(
                        disp[[key_col, "total", "errors_raw", "errors_off", "Accuracy Raw", "Accuracy +W", "Error Rate +W %"]],
                        width="stretch",
                        hide_index=True,
                    )

            # Deep-dive investigations: Imbalance -> Healthy & Bearing -> Healthy (Motor Base)
            d1, d2 = st.columns(2, gap="medium")
            with d1:
                imb = oof_rep["imbalance"]
                imb_rows = "".join(
                    f"<tr><td><code>{html.escape(r['metric'])}</code></td>"
                    f"<td class='num'>{r['missed_as_healthy_med']:.3f}</td>"
                    f"<td class='num'>{r['detected_med']:.3f}</td>"
                    f"<td class='num'>{r['delta']:+.3f}</td></tr>"
                    for _, r in imb["comparison"].iterrows()
                )
                mb_rows = "".join(
                    f"<tr><td>{html.escape(str(r['sensor_mount']))}</td>"
                    f"<td class='num'>{int(r['total']):,}</td>"
                    f"<td class='num'>{int(r['to_healthy'])}</td>"
                    f"<td class='num'>{r['rate_pct']:.2f}%</td></tr>"
                    for _, r in imb["by_mount"].iterrows()
                )
                render_html(
                    f"""
                    <div class="fd-mini-head" style="border-top:1px solid #E5E9F0; padding-top:0.55rem;">Investigation 1 · Imbalance → Healthy</div>
                    <div class="fd-cue">
                        <b>{imb['to_healthy_off']}</b> of {imb['total']:,} Imbalance windows predicted as Healthy with W (raw: <b>{imb['to_healthy_raw']}</b>).
                        Median feature comparison (missed vs detected):
                    </div>
                    <div class="fd-table-wrap">
                        <table class="fd-clean-table">
                            <thead><tr><th>Feature</th><th class="num">Missed→H</th><th class="num">Detected</th><th class="num">Delta</th></tr></thead>
                            <tbody>{imb_rows}</tbody>
                        </table>
                    </div>
                    <div class="fd-mini-head" style="margin-top:0.5rem;">Imbalance → Healthy by Mount</div>
                    <div class="fd-table-wrap">
                        <table class="fd-clean-table">
                            <thead><tr><th>Mount</th><th class="num">Total</th><th class="num">Missed→H</th><th class="num">Rate</th></tr></thead>
                            <tbody>{mb_rows}</tbody>
                        </table>
                    </div>
                    """
                )
            with d2:
                brg = oof_rep["bearing"]
                brg_m_rows = "".join(
                    f"<tr><td>{html.escape(str(r['sensor_mount']))}</td>"
                    f"<td class='num'>{int(r['total']):,}</td>"
                    f"<td class='num'>{int(r['to_healthy'])}</td>"
                    f"<td class='num'>{r['to_healthy_pct']:.2f}%</td>"
                    f"<td class='num'>{r['recall'] * 100:.2f}%</td></tr>"
                    for _, r in brg["by_mount"].iterrows()
                )
                brg_cmp_rows = "".join(
                    f"<tr><td><code>{html.escape(r['metric'])}</code></td>"
                    f"<td class='num'>{r['mb_missed_as_healthy_med']:.3f}</td>"
                    f"<td class='num'>{r['mb_detected_med']:.3f}</td>"
                    f"<td class='num'>{r['delta']:+.3f}</td></tr>"
                    for _, r in brg["mb_comparison"].iterrows()
                )
                render_html(
                    f"""
                    <div class="fd-mini-head" style="border-top:1px solid #E5E9F0; padding-top:0.55rem;">Investigation 2 · Bearing Fault → Healthy (Motor Base)</div>
                    <div class="fd-cue">
                        <b>{brg['to_healthy_off']}</b> of {brg['total']:,} Bearing Fault windows predicted as Healthy with W (raw: <b>{brg['to_healthy_raw']}</b>; on motor_base: <b>{brg['mb_to_healthy_off']}</b>).
                        Association shown below — descriptive only, not causal proof:
                    </div>
                    <div class="fd-table-wrap">
                        <table class="fd-clean-table">
                            <thead><tr><th>Mount</th><th class="num">Total</th><th class="num">Missed→H</th><th class="num">Miss %</th><th class="num">Recall</th></tr></thead>
                            <tbody>{brg_m_rows}</tbody>
                        </table>
                    </div>
                    <div class="fd-mini-head" style="margin-top:0.5rem;">Motor Base Bearing Faults (Missed→H vs Detected)</div>
                    <div class="fd-table-wrap">
                        <table class="fd-clean-table">
                            <thead><tr><th>Feature</th><th class="num">Missed→H</th><th class="num">Detected</th><th class="num">Delta</th></tr></thead>
                            <tbody>{brg_cmp_rows}</tbody>
                        </table>
                    </div>
                    """
                )

            with st.expander("Controlled Bearing Fault Breakdown (Machine Type & Bearing Model × Mount)", expanded=False):
                bc1, bc2 = st.columns(2)
                with bc1:
                    st.dataframe(brg["ctrl_machine_type"], width="stretch", hide_index=True)
                with bc2:
                    st.dataframe(brg["ctrl_bearing_model"], width="stretch", hide_index=True)

            aud = oof_rep["audit"]
            render_html(
                f"""
                <div class="fd-summary-note">
                    <b>Validation Transparency Audit (5-Fold StratifiedKFold, seed=2026):</b>
                    Duplicate IDs: <code>{aud['duplicate_ids']}</code> ·
                    Duplicate metadata tuples: <code>{aud['duplicate_meta_tuples']}</code> ·
                    Ridge baselines fit strictly in-fold: <code>{aud['ridge_fit_in_fold']}</code> ·
                    Physical machine/session ID in metadata: <code>{aud['has_physical_machine_id']}</code> / <code>{aud['has_session_id']}</code> (group-aware CV cannot be verified without those IDs).
                    Note: OOF Macro-F1 (<code>{cv['ens_off_f1']:.4f}</code>) includes class offsets <code>W</code> tuned on OOF and is distinct from Public LB (<code>0.9851</code>).
                </div>
                """
            )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_css()
    art_check = fd_inference.verify_model_artifacts(MODEL_DIR, DATA_DIR)
    if not art_check["ok"]:
        st.error("Model artifact verification failed:\n- " + "\n- ".join(art_check["issues"]))
        st.stop()
    for warn_msg in art_check["warnings"]:
        st.warning(warn_msg)

    bundle = get_bundle()
    ds = get_datasets()
    has_ds = bool(ds.get("available", True))
    presets, baselines = get_presets_and_baselines()
    init_state(presets, baselines)

    cv = bundle["cv_metrics"]
    lang = cur_lang()
    kpi_train = f"{len(ds['train_df']):,}" if has_ds else "Excluded"
    kpi_test = f"{len(ds['test_df']):,}" if has_ds else "Upload"
    demo_badge = "DEMO" if has_ds else "CLOUD UPLOAD"
    render_html(
        f"""
        <div class="fd-header">
            <div class="fd-brand">
                {header_logo_svg()}
                <div>
                    <div class="fd-title-row">
                        <div class="fd-title">Factory Doctor · Vibration HMI</div>
                        <span class="fd-demo-pill">{demo_badge}</span>
                    </div>
                    <div class="fd-subtitle">{html.escape(fd_phase3.t('subtitle', lang))}</div>
                </div>
            </div>
            <div class="fd-kpis">
                <div class="fd-kpi"><div class="fd-kpi-label">Train</div><div class="fd-kpi-val">{kpi_train}</div></div>
                <div class="fd-kpi"><div class="fd-kpi-label">Test</div><div class="fd-kpi-val">{kpi_test}</div></div>
                <div class="fd-kpi"><div class="fd-kpi-label">Sample Rate</div><div class="fd-kpi-val">2,048 Hz</div></div>
                <div class="fd-kpi"><div class="fd-kpi-label">5-Fold OOF F1</div><div class="fd-kpi-val accent">{cv['ens_off_f1']:.4f}</div></div>
            </div>
        </div>
        """
    )
    if not has_ds:
        cloud_msg = (
            "MODE CLOUD UPLOAD: Dataset kompetisi tidak disertakan di repositori publik. Inferensi 642 fitur nyata berjalan penuh pada file .csv/.npy unggahan Anda atau gelombang demo sintetis (BUKAN data kompetisi)."
            if lang == "id"
            else "CLOUD UPLOAD MODE: Competition datasets are excluded from the public repository. Real 642-feature LightGBM + XGBoost inference runs live on your uploaded .csv/.npy files or clearly labeled synthetic demo waveforms (NOT competition data)."
        )
        render_html(f'<div class="fd-audio-note">{html.escape(cloud_msg)}</div>')

    # Balanced 3-column HMI console navigation + compact EN | ID switcher
    n1, n2, n3, n_lang = st.columns([1.0, 1.0, 1.0, 0.44], vertical_alignment="center")
    nav_items = [
        (n1, "monitor", fd_phase3.t("nav_monitor", lang)),
        (n2, "lab", fd_phase3.t("nav_lab", lang)),
        (n3, "batch", fd_phase3.t("nav_batch", lang)),
    ]
    for col, key, label in nav_items:
        active = st.session_state["nav_view"] == key
        if col.button(label, key=f"nav_{key}", type="primary" if active else "secondary", width="stretch"):
            st.session_state["nav_view"] = key
            st.rerun()
    with n_lang:
        st.segmented_control(
            "Lang",
            ["en", "id"],
            format_func=lambda v: v.upper(),
            key="ui_lang",
            label_visibility="collapsed",
            width="stretch",
        )

    view = st.session_state["nav_view"]
    if view == "monitor":
        render_monitor_view(bundle, ds, presets)
    elif view == "lab":
        render_lab_view(bundle, ds, baselines)
    else:
        render_batch_view(bundle, ds)


if __name__ == "__main__":
    main()
