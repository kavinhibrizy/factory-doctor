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

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "experiments" / "cache"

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
    "imbalance": "Dominant 1X radial peak — mass eccentricity suspected.",
    "misalignment": "Elevated 2X/3X harmonics — shaft or coupling offset.",
    "bearing_fault": "Periodic BPFO/BPFI impacts in 400–980 Hz envelope.",
    "looseness": "Rich integer + half-order harmonics — base or bolt rattle.",
}

FAULT_ACTION = {
    "healthy": "Routine monitoring",
    "imbalance": "Schedule rotor balancing",
    "misalignment": "Check coupling alignment",
    "bearing_fault": "Inspect bearing housing",
    "looseness": "Torque anchor bolts",
}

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
        .fd-subtitle {{
            color: #94A3B8;
            font-size: 0.73rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin: 0.1rem 0 0 0;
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
        /* Remove footer clutter */
        footer {{ visibility: hidden; }}
        /* Tasteful industrial SVG animations */
        @keyframes fd-pulse {{
            0%, 100% {{ opacity: 0.12; }}
            50% {{ opacity: 0.38; }}
        }}
        @keyframes fd-spin {{
            from {{ transform: rotate(0deg); }}
            to {{ transform: rotate(360deg); }}
        }}
        @keyframes fd-wobble {{
            0%, 100% {{ transform: translate(0px, 0px); }}
            25% {{ transform: translate(0px, -1.6px); }}
            75% {{ transform: translate(0px, 1.6px); }}
        }}
        @keyframes fd-rattle {{
            0%, 100% {{ transform: translateY(0px); }}
            20% {{ transform: translateY(-1.4px); }}
            50% {{ transform: translateY(1.2px); }}
            80% {{ transform: translateY(-0.8px); }}
        }}
        .fd-pulse {{ animation: fd-pulse 1.25s ease-in-out infinite; }}
        .fd-spin-slow {{
            transform-box: fill-box;
            transform-origin: center;
            animation: fd-spin 7s linear infinite;
        }}
        .fd-spin-fast {{
            transform-box: fill-box;
            transform-origin: center;
            animation: fd-spin 2.4s linear infinite;
        }}
        .fd-wobble {{
            transform-box: fill-box;
            transform-origin: center;
            animation: fd-wobble 0.28s linear infinite;
        }}
        .fd-rattle {{
            animation: fd-rattle 0.22s linear infinite;
        }}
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
) -> str:
    """Precision CAD-style factory rotating-asset schematic with live fault overlays."""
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
        "imbalance": "FAULT: 1X UNBALANCE",
        "misalignment": "FAULT: 2X OFFSET",
        "bearing_fault": "FAULT: BEARING IMPACT",
        "looseness": "FAULT: BASE RATTLE",
    }.get(fault, "MONITORING")

    unit_name = fd_core.MACHINE_LABELS.get(machine_type, machine_type.upper()).upper()
    mount_short = "BEARING HSG" if sensor_mount == "bearing_housing" else "MOTOR BASE"
    safe_id = html.escape(str(asset_id))
    safe_unit = html.escape(unit_name)
    f1 = rpm / 60.0

    # Subtle live motion class
    rotor_cls = "fd-spin-fast" if rpm >= 2100 else "fd-spin-slow"
    base_cls = "fd-rattle" if fault == "looseness" else ""
    driven_cls = "fd-wobble" if fault == "imbalance" else ""

    # Driven unit CAD geometry
    if machine_type == "pump":
        driven_unit = (
            f'<g class="{driven_cls}">'
            '<rect x="282" y="79" width="32" height="19" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.5"/>'
            '<rect x="310" y="74" width="6" height="29" rx="1" fill="#CBD5E1" stroke="#334155" stroke-width="1.4"/>'
            '<rect x="255" y="34" width="18" height="24" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.5"/>'
            '<rect x="250" y="30" width="28" height="6" rx="1" fill="#CBD5E1" stroke="#334155" stroke-width="1.4"/>'
            '<path d="M236 116 L236 72 C236 53, 290 53, 290 72 L290 116 Z" fill="#F8FAFC" stroke="#1E293B" stroke-width="1.8"/>'
            '<circle cx="263" cy="88" r="19" fill="#E2E8F0" stroke="#334155" stroke-width="1.4"/>'
            f'<g class="{rotor_cls}">'
            '<path d="M263 88 L258 72 A17 17 0 0 1 268 72 Z" fill="#94A3B8"/>'
            '<path d="M263 88 L279 83 A17 17 0 0 1 279 93 Z" fill="#94A3B8"/>'
            '<path d="M263 88 L268 104 A17 17 0 0 1 258 104 Z" fill="#94A3B8"/>'
            '<path d="M263 88 L247 93 A17 17 0 0 1 247 83 Z" fill="#94A3B8"/>'
            '</g>'
            '<circle cx="263" cy="88" r="5" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.6"/>'
            '</g>'
        )
    elif machine_type == "fan":
        driven_unit = (
            f'<g class="{driven_cls}">'
            '<circle cx="266" cy="88" r="35" fill="#F8FAFC" stroke="#1E293B" stroke-width="1.8"/>'
            '<circle cx="266" cy="88" r="30" fill="none" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4 3"/>'
            f'<g class="{rotor_cls}">'
            '<path d="M266 88 L258 62 A27 27 0 0 1 274 62 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L287 69 A27 27 0 0 1 293 83 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L291 96 A27 27 0 0 1 281 109 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L274 114 A27 27 0 0 1 258 114 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L245 107 A27 27 0 0 1 239 93 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '<path d="M266 88 L241 80 A27 27 0 0 1 251 67 Z" fill="#94A3B8" stroke="#475569" stroke-width="0.8"/>'
            '</g>'
            '<circle cx="266" cy="88" r="7.5" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.6"/>'
            '<circle cx="266" cy="88" r="2.8" fill="#1E293B"/>'
            '</g>'
        )
    elif machine_type == "compressor":
        driven_unit = (
            f'<g class="{driven_cls}">'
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
            f'<g class="{driven_cls}">'
            '<rect x="233" y="69" width="84" height="36" rx="18" fill="#E2E8F0" stroke="#1E293B" stroke-width="1.8"/>'
            '<line x1="251" y1="74" x2="299" y2="74" stroke="#64748B" stroke-width="1.4" stroke-dasharray="6 4"/>'
            '<line x1="251" y1="100" x2="299" y2="100" stroke="#64748B" stroke-width="1.4" stroke-dasharray="6 4"/>'
            '<circle cx="251" cy="87" r="11" fill="#FFFFFF" stroke="#334155" stroke-width="1.5"/>'
            '<circle cx="299" cy="87" r="11" fill="#FFFFFF" stroke="#334155" stroke-width="1.5"/>'
            f'<g class="{rotor_cls}">'
            '<line x1="251" y1="78" x2="251" y2="96" stroke="#64748B" stroke-width="1.3"/>'
            '<line x1="242" y1="87" x2="260" y2="87" stroke="#64748B" stroke-width="1.3"/>'
            '</g>'
            f'<g class="{rotor_cls}">'
            '<line x1="299" y1="78" x2="299" y2="96" stroke="#64748B" stroke-width="1.3"/>'
            '<line x1="290" y1="87" x2="308" y2="87" stroke="#64748B" stroke-width="1.3"/>'
            '</g>'
            '</g>'
        )

    # Fault overlay highlights
    if fault == "healthy":
        fault_fx = (
            f'<circle cx="173" cy="88" r="16" fill="none" stroke="{color}" stroke-width="1.4" stroke-dasharray="3 3" opacity="0.65"/>'
            f'<circle cx="266" cy="88" r="24" fill="none" stroke="{color}" stroke-width="1.2" stroke-dasharray="4 4" opacity="0.45"/>'
        )
    elif fault == "imbalance":
        fault_fx = (
            f'<circle cx="266" cy="88" r="28" fill="{color}" class="fd-pulse"/>'
            f'<path d="M242 54 C255 44, 277 44, 290 54" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
            f'<path d="M242 122 C255 132, 277 132, 290 122" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
        )
    elif fault == "misalignment":
        fault_fx = (
            f'<rect x="196" y="62" width="22" height="52" rx="4" fill="{color}" class="fd-pulse"/>'
            f'<line x1="204" y1="48" x2="204" y2="128" stroke="{color}" stroke-width="1.8" stroke-dasharray="4 3"/>'
            f'<line x1="211" y1="48" x2="211" y2="128" stroke="{color}" stroke-width="1.4" stroke-dasharray="2 3" opacity="0.7"/>'
            f'<path d="M188 53 L200 53 M214 123 L226 123" stroke="{color}" stroke-width="2.1" stroke-linecap="round"/>'
        )
    elif fault == "bearing_fault":
        fault_fx = (
            f'<circle cx="173" cy="88" r="24" fill="{color}" class="fd-pulse"/>'
            f'<circle cx="173" cy="88" r="16" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<circle cx="173" cy="88" r="22" fill="none" stroke="{color}" stroke-width="1.1" stroke-dasharray="3 3"/>'
        )
    else:  # looseness
        fault_fx = (
            f'<path d="M74 146 L81 139 L88 146 M140 146 L147 139 L154 146 M280 146 L287 139 L294 146" '
            f'fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" class="fd-pulse"/>'
            f'<rect x="46" y="130" width="276" height="12" rx="2" fill="{color}" class="fd-pulse"/>'
        )

    # Accelerometer sensor position follows sensor_mount
    if sensor_mount == "bearing_housing":
        sx, sy = 173, 62
        sensor_svg = (
            f'<line x1="{sx}" y1="{sy}" x2="{sx}" y2="42" stroke="#1E293B" stroke-width="1.6"/>'
            f'<rect x="{sx - 6}" y="35" width="12" height="9" rx="1.5" fill="#1E293B"/>'
            f'<path d="M{sx} 35 C{sx} 27, {sx + 20} 27, {sx + 26} 32" fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="2 1.5"/>'
            f'<circle cx="{sx}" cy="{sy}" r="4.2" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
            f'<text x="{sx + 10}" y="42" font-size="7.5" font-weight="700" fill="#334155" font-family="Consolas, monospace">ACCEL</text>'
        )
    else:
        sx, sy = 108, 130
        sensor_svg = (
            f'<line x1="{sx}" y1="{sy}" x2="{sx}" y2="147" stroke="#1E293B" stroke-width="1.6"/>'
            f'<rect x="{sx - 6}" y="145" width="12" height="9" rx="1.5" fill="#1E293B"/>'
            f'<path d="M{sx + 6} 149 C{sx + 18} 149, {sx + 22} 154, {sx + 30} 153" fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="2 1.5"/>'
            f'<circle cx="{sx}" cy="{sy}" r="4.2" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
            f'<text x="{sx - 44}" y="153" font-size="7.5" font-weight="700" fill="#334155" font-family="Consolas, monospace">ACCEL</text>'
        )

    pat_id = f"fdgrid_{html.escape(uid)}"
    return (
        f'<svg viewBox="0 0 360 176" width="100%" height="176" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:{status_bg}; border:1px solid #D5DCE4; border-radius:8px; display:block;">'
        f'<defs><pattern id="{pat_id}" width="18" height="18" patternUnits="userSpaceOnUse">'
        '<path d="M 18 0 L 0 0 0 18" fill="none" stroke="#CBD5E1" stroke-width="0.45" opacity="0.55"/>'
        '</pattern></defs>'
        f'<rect width="360" height="176" fill="url(#{pat_id})"/>'
        # Top status strip inside blueprint
        f'<rect x="10" y="9" width="138" height="18" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.9"/>'
        f'<circle cx="20" cy="18" r="3.4" fill="{color}"/>'
        f'<text x="28" y="21" font-size="8" font-weight="700" fill="{color}" font-family="Consolas, monospace">{tag_text}</text>'
        f'<text x="349" y="21" text-anchor="end" font-size="8" font-weight="700" fill="#475569" font-family="Consolas, monospace">{safe_id} · {rpm:.0f} RPM ({f1:.1f} HZ)</text>'
        # Floor hatching + baseplate
        '<line x1="30" y1="142" x2="334" y2="142" stroke="#64748B" stroke-width="1.3"/>'
        '<path d="M40 142 L34 148 M56 142 L50 148 M72 142 L66 148 M194 142 L188 148 M210 142 L204 148 M226 142 L220 148 M242 142 L236 148 M258 142 L252 148 M316 142 L310 148" stroke="#94A3B8" stroke-width="1"/>'
        f'<g class="{base_cls}">'
        '<rect x="46" y="130" width="276" height="12" rx="2" fill="#CBD5E1" stroke="#1E293B" stroke-width="1.6"/>'
        '<rect x="74" y="125" width="14" height="5" rx="1" fill="#475569"/>'
        '<rect x="140" y="125" width="14" height="5" rx="1" fill="#475569"/>'
        '<rect x="280" y="125" width="14" height="5" rx="1" fill="#475569"/>'
        # Motor unit (left)
        '<rect x="58" y="54" width="90" height="68" rx="5" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.8"/>'
        '<line x1="72" y1="64" x2="134" y2="64" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="72" y1="73" x2="134" y2="73" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="72" y1="103" x2="134" y2="103" stroke="#94A3B8" stroke-width="1.6"/>'
        '<line x1="72" y1="112" x2="134" y2="112" stroke="#94A3B8" stroke-width="1.6"/>'
        '<rect x="85" y="42" width="36" height="12" rx="2" fill="#E2E8F0" stroke="#334155" stroke-width="1.4"/>'
        '<rect x="44" y="64" width="14" height="48" rx="3" fill="#CBD5E1" stroke="#1E293B" stroke-width="1.5"/>'
        '<rect x="68" y="122" width="14" height="8" fill="#94A3B8" stroke="#334155" stroke-width="1.2"/>'
        '<rect x="126" y="122" width="14" height="8" fill="#94A3B8" stroke="#334155" stroke-width="1.2"/>'
        # Drive shaft
        '<rect x="148" y="82" width="88" height="12" fill="#94A3B8" stroke="#1E293B" stroke-width="1.4"/>'
        # Pillow-block bearing housing + visible rolling elements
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
        # Flexible coupling
        '<rect x="199" y="71" width="16" height="34" rx="2" fill="#334155" stroke="#0F172A" stroke-width="1.4"/>'
        '<line x1="207" y1="71" x2="207" y2="105" stroke="#F97316" stroke-width="1.8"/>'
        f'{driven_unit}'
        '</g>'
        f'{fault_fx}'
        f'{sensor_svg}'
        # Component captions
        '<text x="103" y="91" text-anchor="middle" font-size="8.5" font-weight="700" fill="#475569" font-family="Consolas, monospace">DRIVE MOTOR</text>'
        f'<text x="268" y="164" text-anchor="middle" font-size="7.5" font-weight="700" fill="#64748B" font-family="Consolas, monospace">{safe_unit}</text>'
        f'<text x="173" y="164" text-anchor="middle" font-size="7.5" font-weight="600" fill="#64748B" font-family="Consolas, monospace">MOUNT: {mount_short}</text>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_bundle() -> dict[str, Any]:
    return fd_core.load_bundle(MODEL_DIR)


@st.cache_resource(show_spinner=False)
def get_datasets() -> dict[str, Any]:
    train_df = pd.read_csv(DATA_DIR / "train_machines.csv")
    test_df = pd.read_csv(DATA_DIR / "test_machines.csv")
    train_df["bearing_model"] = train_df["bearing_model"].astype(str)
    test_df["bearing_model"] = test_df["bearing_model"].astype(str)
    train_vib = np.load(DATA_DIR / "train_vibration.npy", mmap_mode="r")
    test_vib = np.load(DATA_DIR / "test_vibration.npy", mmap_mode="r")
    F_tr = pd.read_pickle(CACHE_DIR / "F_train.pkl").astype(np.float32) if (CACHE_DIR / "F_train.pkl").exists() else None
    F_te = pd.read_pickle(CACHE_DIR / "F_test.pkl").astype(np.float32) if (CACHE_DIR / "F_test.pkl").exists() else None
    return {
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
    bundle = get_bundle()
    ds = get_datasets()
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
    bdf = bundle["bearings"]
    hit = bdf[bdf["bearing_model"] == str(bearing_model)]
    return hit.iloc[0].to_dict() if not hit.empty else bdf.iloc[0].to_dict()


def score_dataset_row(source: str, idx: int, use_offsets: bool) -> dict[str, Any]:
    bundle = get_bundle()
    ds = get_datasets()
    df = ds["train_df"] if source == "Train set" else ds["test_df"]
    vib = ds["train_vib"] if source == "Train set" else ds["test_vib"]
    F_cache = ds["F_train"] if source == "Train set" else ds["F_test"]
    meta_row = df.iloc[idx].to_dict()
    sig = np.asarray(vib[idx], dtype=np.float32)

    if F_cache is not None:
        G = fd_core.apply_healthy_ridges(F_cache.iloc[[idx]].reset_index(drop=True), bundle["ridges"])
        pred = fd_core.predict_from_642(G, bundle, use_offsets=use_offsets)
    else:
        pred = fd_core.predict_single_signal(sig, meta_row, bundle, use_offsets=use_offsets)

    diag = fd_core.compute_signal_diagnostics(sig, float(meta_row["rpm"]), bearing_row_for(bundle, meta_row["bearing_model"]))
    return {"meta": meta_row, "sig": sig, "pred": pred, "diag": diag}


def parse_uploaded_signals(uploaded_file) -> tuple[np.ndarray | None, str | None]:
    """Read 1D or 2D .npy / .csv vibration arrays cleanly into (n, 2048) float32."""
    raw = uploaded_file.read()
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".npy"):
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        elif name.endswith(".csv"):
            df_up = pd.read_csv(io.BytesIO(raw), header=None)
            num = df_up.apply(pd.to_numeric, errors="coerce").dropna(how="all", axis=0).dropna(how="all", axis=1)
            arr = num.values
        else:
            return None, "Unsupported format. Upload .npy or .csv."
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim == 2 and arr.shape[1] == 1 and arr.shape[0] >= 128:
            arr = arr.T
        if arr.ndim != 2 or arr.shape[0] == 0:
            return None, "Expected 1D signal (2048,) or 2D batch (N, 2048)."
        if arr.shape[1] != fd_core.FS:
            if arr.shape[1] > fd_core.FS:
                arr = arr[:, : fd_core.FS]
            else:
                pad = np.zeros((arr.shape[0], fd_core.FS - arr.shape[1]), dtype=np.float32)
                arr = np.concatenate([arr, pad], axis=1)
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr, None
    except Exception as exc:
        return None, f"Could not parse file: {exc}"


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
                tooltip=[alt.Tooltip("Series:N"), alt.Tooltip("Time:Q", format=".3f"), alt.Tooltip("Amp:Q", format=".3f")],
            )
        )
    else:
        chart = (
            alt.Chart(df)
            .mark_line(strokeWidth=1.15, color=color)
            .encode(
                x=alt.X("Time:Q", title="Time (s)"),
                y=alt.Y("Amp:Q", title="Acceleration (g)"),
                tooltip=[alt.Tooltip("Time:Q", format=".3f", title="Time (s)"), alt.Tooltip("Amp:Q", format=".3f", title="Accel (g)")],
            )
        )
    return _base_chart_cfg(chart.interactive(bind_y=False).properties(height=255))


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
                tooltip=[alt.Tooltip("Series:N"), alt.Tooltip("Hz:Q", format=".0f"), alt.Tooltip("Amp:Q", format=".4f")],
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
                tooltip=[alt.Tooltip("Hz:Q", format=".0f", title="Freq (Hz)"), alt.Tooltip("Amp:Q", format=".4f", title="Amp (g)")],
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
    return _base_chart_cfg(alt.layer(*layers).interactive(bind_y=False).properties(height=255))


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
                tooltip=[alt.Tooltip("Series:N"), alt.Tooltip("Hz:Q", format=".0f"), alt.Tooltip("Amp:Q", format=".4f")],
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
                tooltip=[alt.Tooltip("Hz:Q", format=".0f", title="Freq (Hz)"), alt.Tooltip("Amp:Q", format=".4f", title="Env (g)")],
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
            .encode(x="Hz:Q", color=alt.Color("Color:N", scale=None, legend=None), tooltip=[alt.Tooltip("Tag:N"), alt.Tooltip("Hz:Q", format=".1f")])
        )
        layers.append(
            alt.Chart(mdf)
            .mark_text(align="left", dx=3, font="Consolas, monospace", fontSize=9, fontWeight="bold")
            .encode(x="Hz:Q", y=alt.value(11), text="Tag:N", color=alt.Color("Color:N", scale=None, legend=None))
        )
    return _base_chart_cfg(alt.layer(*layers).interactive(bind_y=False).properties(height=255))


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
        "mon_idx": presets["bearing_fault"],
        "mon_preset": "bearing_fault",
        "mon_ctl_ver": 0,
        "mon_use_offsets": True,
        "mon_scope": "Envelope",
        "mon_max_hz": 320,
        "mon_show_orders": True,
        "mon_show_hum": True,
        "lab_base_idx": baselines[0],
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
        <div class="fd-cue">{html.escape(FAULT_CUE[pred_label])} · <b>Action:</b> {html.escape(FAULT_ACTION[pred_label])}.</div>
        """
    )


def render_monitor_view(bundle: dict[str, Any], ds: dict[str, Any], presets: dict[str, int]) -> None:
    render_html('<div class="fd-lead">Inspect real factory vibration signals, active fault location, and LightGBM + XGBoost consensus.</div>')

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
        if p_cols[5].button("Random", key="preset_random", type="secondary", width="stretch"):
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

    # Balanced 2-column HMI workspace
    col_left, col_right = st.columns([1.08, 1.0], gap="medium")
    with col_left:
        with st.container(border=True):
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">Asset Schematic &amp; Telemetry</span>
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
                    <b>Mount:</b> {html.escape(fd_core.MOUNT_LABELS[meta['sensor_mount']])} · <code>ACCEL</code> marker tracks active sensor &amp; fault zone.
                </div>
                """
            )

    with col_right:
        with st.container(border=True):
            mode_tag = "ENS + W" if st.session_state["mon_use_offsets"] else "ENS RAW"
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">Diagnosis &amp; Consensus</span>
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

    # Full-width Signal Scope
    with st.container(border=True):
        s_title, s_mode, s_hz, s_t1, s_t2 = st.columns([1.4, 2.0, 1.0, 0.85, 0.85], vertical_alignment="bottom")
        with s_title:
            render_html('<div class="fd-card-title" style="padding-bottom:0.45rem;">Interactive Signal Scope</div>')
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


def render_lab_view(bundle: dict[str, Any], ds: dict[str, Any], baselines: list[int]) -> None:
    render_html('<div class="fd-lead">Start from a healthy machine or upload a 2,048-sample signal, inject physical fault harmonics, and watch the model react live.</div>')

    train_df = ds["train_df"]
    train_vib = ds["train_vib"]
    bearing_list = bundle["bearings"]["bearing_model"].tolist()

    # Source selection strip
    with st.container(border=True):
        l_src, l_pick, l_off = st.columns([1.15, 2.9, 0.95], vertical_alignment="bottom")
        with l_src:
            src_mode = st.selectbox("Baseline source", ["Healthy asset", "Upload .npy / .csv"], key="ui_lab_src")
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
        else:
            with l_pick:
                up = st.file_uploader("Vibration file (1D or N×2048)", type=["npy", "csv"], label_visibility="collapsed", key="ui_lab_up")
            if up is not None:
                arr, err = parse_uploaded_signals(up)
                if err:
                    st.error(err)
                elif arr is not None:
                    custom_sig = arr[0]
            base_meta = train_df.iloc[baselines[0]].to_dict()
            base_meta["id"] = "UPLOAD-01" if custom_sig is not None else "DEMO-BASE"
            base_sig = custom_sig if custom_sig is not None else np.asarray(train_vib[baselines[0]], dtype=np.float32)
        with l_off:
            use_off = st.toggle("Offsets (W)", value=st.session_state["lab_use_offsets"], key="ui_lab_off")
            st.session_state["lab_use_offsets"] = use_off

    col_ctrl, col_live = st.columns([0.96, 1.12], gap="medium")
    with col_ctrl:
        with st.container(border=True):
            render_html('<div class="fd-card-head"><span class="fd-card-title">Fault Injection Controls</span><span class="fd-chip">REAL-TIME</span></div>')
            b_cols = st.columns(5)
            scenarios = [
                ("Reset", (0.0, 0.0, 0.0, 0.0, 0.0)),
                ("+1X", (1.2, 0.0, 0.0, 0.0, 0.0)),
                ("+2X", (0.0, 1.0, 0.0, 0.0, 0.0)),
                ("+BRG", (0.0, 0.0, 1.1, 0.0, 0.0)),
                ("+LSE", (0.0, 0.0, 0.0, 0.85, 0.0)),
            ]
            for col, (lbl, vals) in zip(b_cols, scenarios):
                if col.button(lbl, key=f"lab_sc_{lbl}", width="stretch"):
                    _set_lab_scenario(*vals)
                    st.rerun()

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
                    <span class="fd-card-title">Live Machine Response</span>
                    <span class="fd-chip">BASE: {html.escape(FAULT_SHORT[b_lbl_cls].upper())}</span>
                </div>
                """
            )
            render_html(render_machine_svg(mtype, i_lbl_cls, mount, float(rpm), str(eff_meta["id"]), uid="lab"))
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

    # Full-width Baseline vs Injected comparison
    with st.container(border=True):
        c_t, c_m, c_h = st.columns([1.6, 2.0, 1.0], vertical_alignment="bottom")
        with c_t:
            render_html('<div class="fd-card-title" style="padding-bottom:0.45rem;">Baseline vs Injected Spectrum</div>')
        with c_m:
            lab_scope = st.segmented_control(
                "Compare",
                ["FFT Spectrum", "Envelope", "Waveform"],
                default=st.session_state["lab_scope"],
                key="ui_lab_scope",
                width="stretch",
            )
            if lab_scope:
                st.session_state["lab_scope"] = lab_scope
        with c_h:
            l_hz = st.selectbox("Max Hz", [200, 320, 500, 1024], index=1, key="ui_lab_hz", disabled=(st.session_state["lab_scope"] == "Waveform"))

        sc = st.session_state["lab_scope"]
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


def _run_batch_scan(bundle: dict[str, Any], ds: dict[str, Any], source: str, n_rows: int, seed: int) -> pd.DataFrame:
    df = ds["train_df"] if source == "Train set" else ds["test_df"]
    F_cache = ds["F_train"] if source == "Train set" else ds["F_test"]
    vib = ds["train_vib"] if source == "Train set" else ds["test_vib"]
    rng = np.random.default_rng(seed)
    n_pick = min(n_rows, len(df))
    idxs = np.sort(rng.choice(len(df), size=n_pick, replace=False))
    sub = df.iloc[idxs].reset_index(drop=True)

    if F_cache is not None:
        G = fd_core.apply_healthy_ridges(F_cache.iloc[idxs].reset_index(drop=True), bundle["ridges"])
    else:
        F_new = fd_core.extract_634_features(np.asarray(vib[idxs], dtype=np.float32), sub, bundle["bearings"])
        G = fd_core.apply_healthy_ridges(F_new, bundle["ridges"])

    pred = fd_core.predict_from_642(G, bundle, use_offsets=True)
    p_lgb_cls = pred["p_lgb"].argmax(axis=1)
    p_xgb_cls = pred["p_xgb"].argmax(axis=1)
    conf = pred["p_ens"].max(axis=1)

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
            "Agree": np.where(p_lgb_cls == p_xgb_cls, "LGB=XGB", "Split"),
            "Action": [FAULT_ACTION[c] for c in pred["pred_label"]],
        }
    )
    if source == "Train set" and "label" in sub.columns:
        out["Actual"] = [FAULT_SHORT[c] for c in sub["label"].values]
        out["Status"] = np.where(sub["label"].values == np.array(pred["pred_label"]), "Match", "Miss")
    return out


def render_batch_view(bundle: dict[str, Any], ds: dict[str, Any]) -> None:
    render_html('<div class="fd-lead">Screen a fleet batch, export CSV reports, or verify 5-fold LightGBM + XGBoost validation metrics.</div>')

    # Fleet screening panel
    with st.container(border=True):
        render_html('<div class="fd-card-head"><span class="fd-card-title">Fleet Batch Screener</span><span class="fd-chip">CACHED 642 FEATURES</span></div>')
        b_src, b_n, b_btn, b_dl = st.columns([1.2, 0.9, 1.1, 1.0], vertical_alignment="bottom")
        with b_src:
            batch_src = st.selectbox("Source", ["Test set", "Train set"], key="ui_batch_src")
        with b_n:
            n_pick = st.selectbox("Sample size", [50, 100, 250], index=1, key="ui_batch_n")
        with b_btn:
            run_scan = st.button("Scan fleet", type="primary", width="stretch", key="btn_scan_fleet")
        if run_scan or st.session_state["batch_df"] is None:
            seed = int(np.random.default_rng().integers(1, 99999)) if run_scan else 2026
            st.session_state["batch_df"] = _run_batch_scan(bundle, ds, batch_src, int(n_pick), seed=seed)
            st.session_state["batch_source_label"] = batch_src

        bdf: pd.DataFrame = st.session_state["batch_df"]
        csv_bytes = bdf.drop(columns=["row_idx", "pred_raw"]).to_csv(index=False).encode("utf-8")
        with b_dl:
            st.download_button(
                "Export CSV",
                data=csv_bytes,
                file_name=f"factory_doctor_batch_{len(bdf)}.csv",
                mime="text/csv",
                width="stretch",
            )

        # Compact 5-column class count summary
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

        f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.85, 1.05], vertical_alignment="bottom")
        with f1:
            mt_f = st.selectbox("Filter type", ["All"] + fd_core.MACHINE_TYPES, key="ui_bf_mt")
        with f2:
            pf_opts = ["All"] + [FAULT_SHORT[c] for c in FAULT_ORDER]
            pr_f = st.selectbox("Filter prediction", pf_opts, key="ui_bf_pr")

        show_df = bdf.copy()
        if mt_f != "All":
            show_df = show_df[show_df["Machine"] == mt_f]
        if pr_f != "All":
            show_df = show_df[show_df["Predicted"] == pr_f]

        insp_opts = [f"{r['Asset ID']} · {r['Predicted']} ({r['Confidence']:.1f}%)" for _, r in show_df.head(100).iterrows()]
        with f3:
            chosen_insp = st.selectbox("Send to Monitor", insp_opts if insp_opts else ["—"], key="ui_bf_insp", disabled=not insp_opts)
        with f4:
            if st.button("Open Monitor", width="stretch", disabled=not insp_opts, key="btn_open_mon"):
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

    # Model health & validation panel
    cv = bundle["cv_metrics"]
    col_cv, col_imp = st.columns([1.05, 1.0], gap="medium")
    with col_cv:
        with st.container(border=True):
            render_html(
                f"""
                <div class="fd-card-head">
                    <span class="fd-card-title">5-Fold OOF Validation</span>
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
                """
                <div class="fd-card-head">
                    <span class="fd-card-title">Top Physics Features (Gain %)</span>
                    <span class="fd-chip">LIGHTGBM FULL</span>
                </div>
                """
            )
            st.altair_chart(build_feature_importance_chart(bundle["feature_importance"]), width="stretch")
            # Summarize top-20 feature families live
            fam_totals = {"Orders & Harmonics": 0.0, "Envelope & Bearing": 0.0, "Healthy Ridge Excess": 0.0, "Time / Spectral / Other": 0.0}
            for item in bundle["feature_importance"]:
                fn = item["feature"]
                gp = float(item["gain_pct"])
                if fn.startswith("excess_"):
                    fam_totals["Healthy Ridge Excess"] += gp
                elif "env_" in fn or fn.startswith(("e250_", "e350_", "e450_", "e650_", "burst_", "b_env_", "b_bp_")):
                    fam_totals["Envelope & Bearing"] += gp
                elif any(tok in fn for tok in ("ls", "ord_", "o1", "o2", "o3", "harm", "half", "ratio", "n_int", "n_half", "r2_", "r3_", "r0.5")):
                    fam_totals["Orders & Harmonics"] += gp
                else:
                    fam_totals["Time / Spectral / Other"] += gp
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


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    inject_css()
    if not (MODEL_DIR / "bundle_meta.joblib").exists():
        st.error("Model bundle not found in `models/`. Run `train_bundle.py` first.")
        st.stop()

    bundle = get_bundle()
    ds = get_datasets()
    presets, baselines = get_presets_and_baselines()
    init_state(presets, baselines)

    cv = bundle["cv_metrics"]
    render_html(
        f"""
        <div class="fd-header">
            <div class="fd-brand">
                {header_logo_svg()}
                <div>
                    <div class="fd-title">Factory Doctor · Vibration HMI</div>
                    <div class="fd-subtitle">Rotating Equipment Fault Diagnostics · 50/50 LightGBM + XGBoost</div>
                </div>
            </div>
            <div class="fd-kpis">
                <div class="fd-kpi"><div class="fd-kpi-label">Train</div><div class="fd-kpi-val">{len(ds['train_df']):,}</div></div>
                <div class="fd-kpi"><div class="fd-kpi-label">Test</div><div class="fd-kpi-val">{len(ds['test_df']):,}</div></div>
                <div class="fd-kpi"><div class="fd-kpi-label">Sample Rate</div><div class="fd-kpi-val">2,048 Hz</div></div>
                <div class="fd-kpi"><div class="fd-kpi-label">5-Fold OOF F1</div><div class="fd-kpi-val accent">{cv['ens_off_f1']:.4f}</div></div>
            </div>
        </div>
        """
    )

    # Balanced 3-column HMI console navigation
    n1, n2, n3 = st.columns(3)
    nav_items = [
        (n1, "monitor", "Machine Monitor"),
        (n2, "lab", "Fault Injection Lab"),
        (n3, "batch", "Batch & Model Health"),
    ]
    for col, key, label in nav_items:
        active = st.session_state["nav_view"] == key
        if col.button(label, key=f"nav_{key}", type="primary" if active else "secondary", width="stretch"):
            st.session_state["nav_view"] = key
            st.rerun()

    view = st.session_state["nav_view"]
    if view == "monitor":
        render_monitor_view(bundle, ds, presets)
    elif view == "lab":
        render_lab_view(bundle, ds, baselines)
    else:
        render_batch_view(bundle, ds)


if __name__ == "__main__":
    main()
