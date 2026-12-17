"""
NeuroWatch AI - Professional Streamlit UI
Research prototype for explainable speech-based cognitive-decline pattern screening.

IMPORTANT:
- This file changes the Streamlit presentation layer and keeps the existing
  src.inference pipeline as the source of truth for screening results.
- It does NOT retrain or replace the trained models.
"""
from __future__ import annotations

import html
import io
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import yaml

from src.inference.predict import load_inference_artifacts, predict_single_recording
from src.utils.config_loader import get_disclaimer

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
ROOT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_PATH = PROJECT_ROOT / "outputs" / "metrics" / "stage5_cv_results.json"

st.set_page_config(
    page_title="NeuroWatch AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Professional UI theme
# Explicit colours are used on widgets as well as custom HTML so text never
# inherits a low-contrast colour from Streamlit's theme.
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ================================================================
   NEUROWATCH AI — HIGH CONTRAST UI
   The important rule here is: do NOT colour every div/span globally.
   Streamlit renders many internal elements as div/span nodes, so broad
   selectors can accidentally make widget text invisible.
   ================================================================ */
:root {
  --nw-navy:#102f55; --nw-navy-deep:#0a2945; --nw-blue:#1769e8;
  --nw-blue-2:#2d7cf2; --nw-teal:#11a7a0; --nw-purple:#6757e8;
  --nw-bg:#f5f9fe; --nw-white:#ffffff; --nw-text:#18385f;
  --nw-muted:#5d7697; --nw-line:#d3e2f1; --nw-soft:#edf5ff;
  --nw-green:#11785b; --nw-green-bg:#e8f8f2;
  --nw-red:#9f2842; --nw-red-bg:#fff0f4;
  --nw-yellow:#654f00; --nw-yellow-bg:#fff8d8;
}

html, body {
  font-family: Inter, "Segoe UI", Arial, sans-serif !important;
}

[data-testid="stAppViewContainer"] {
  background:linear-gradient(180deg,#f8fbff 0%,#f4f8fd 100%) !important;
  color:var(--nw-text) !important;
}
[data-testid="stMain"] { color:var(--nw-text) !important; }
[data-testid="stHeader"] { background:rgba(248,251,255,.96) !important; }
.block-container { max-width:1320px !important; padding:1rem 2rem 4rem !important; }

/* ---------- Explicit typography ---------- */
h1,h2,h3,h4,h5,h6 { color:var(--nw-navy) !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
  color:var(--nw-text) !important;
  opacity:1 !important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p { color:var(--nw-muted) !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#102f4c 0%,#0b2943 55%,#092239 100%) !important;
  border-right:0 !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color:#f7fbff !important; opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b8cbe0 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  color:#edf5ff !important; padding:.55rem .6rem !important;
  border-radius:10px !important; margin:.06rem 0 !important; opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label span {
  color:#edf5ff !important; opacity:1 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(45,124,242,.18) !important; }
.nw-sidebar-brand { padding:.55rem .1rem 1.25rem; }
.nw-sidebar-logo {
  width:58px;height:58px;border-radius:18px;display:flex;align-items:center;justify-content:center;
  font-size:2rem;background:linear-gradient(145deg,#dff8ff,#bfe8ff);color:#0b5ca5 !important;
  box-shadow:0 8px 20px rgba(0,0,0,.18);margin-bottom:.8rem;
}
.nw-sidebar-brand h2 { margin:0 !important; color:#fff !important; font-size:1.25rem; font-weight:850; }
.nw-sidebar-brand p { margin:.32rem 0 0 !important; color:#b8cbe0 !important; font-size:.76rem; }
.nw-sidebar-footer {
  margin-top:1.5rem;padding:1rem;border:1px solid rgba(128,201,235,.42);border-radius:14px;
  text-align:center;background:rgba(255,255,255,.045);line-height:1.45;color:#d7e4f1 !important;
}
.nw-sidebar-footer * { color:#d7e4f1 !important; opacity:1 !important; }

/* ---------- Header / page intro ---------- */
.nw-topbar { display:flex;justify-content:space-between;align-items:center;gap:1rem;margin-bottom:1rem;padding:.15rem .15rem; }
.nw-brand { display:flex;align-items:center;gap:.6rem;color:var(--nw-navy) !important;font-weight:850;font-size:1.2rem; }
.nw-brand-icon {
 width:38px;height:38px;border-radius:12px;display:flex;align-items:center;justify-content:center;
 background:linear-gradient(145deg,#dff7ff,#dce8ff);font-size:1.35rem;
}
.nw-top-links,.nw-date { color:var(--nw-muted) !important;font-size:.84rem; }
.nw-page-head { margin:1.1rem 0 1rem; }
.nw-page-head .eyebrow { color:#3472bd !important;font-weight:850;letter-spacing:.17em;font-size:.7rem; }
.nw-page-head h2 { color:var(--nw-navy) !important;margin:.32rem 0 .38rem;font-size:2.05rem;letter-spacing:-.025em; }
.nw-page-head p { color:var(--nw-muted) !important;margin:0;font-size:.98rem; }

.nw-disclaimer {
 padding:.88rem 1.05rem;border-radius:11px;background:var(--nw-yellow-bg) !important;
 border:1px solid #eadb8b;color:var(--nw-yellow) !important;font-weight:850;margin:1rem 0 1.1rem;
}
.nw-disclaimer * { color:var(--nw-yellow) !important; }
.nw-disclaimer-sub { color:#5f7695 !important;font-size:.82rem;margin-top:-.55rem;margin-bottom:1rem;line-height:1.45; }

/* ---------- Cards ---------- */
.nw-card {
 background:#fff !important;border:1px solid var(--nw-line);border-radius:18px;padding:1.25rem;
 box-shadow:0 10px 28px rgba(21,58,100,.07);height:100%;
}
.nw-card h3 { color:#12355d !important;margin:.35rem 0 .45rem;font-size:1.08rem; }
.nw-card p { color:var(--nw-muted) !important;line-height:1.55;margin:0; }
.nw-icon { width:50px;height:50px;border-radius:16px;display:flex;align-items:center;justify-content:center;font-size:1.35rem;background:#e8f2ff;color:#0b5ca5 !important; }
.nw-icon.purple { background:#f0ecff; } .nw-icon.green { background:#e2f8f1; } .nw-icon.orange { background:#fff1df; } .nw-icon.teal { background:#e0faf7; }
.nw-section { margin-top:1.45rem; }
.nw-section h3 { color:#12345b !important;font-size:1.35rem;margin-bottom:.7rem; }
.nw-small { color:#687e9d !important;font-size:.8rem;line-height:1.45; }
.nw-info,.nw-success,.nw-alert { border-radius:13px;padding:.95rem 1.05rem;line-height:1.5;margin:.65rem 0; }
.nw-info { background:#eaf4ff !important;border:1px solid #c9def6;color:#24517f !important; }
.nw-success { background:#e9f9f3 !important;border:1px solid #c9ebde;color:#126d55 !important; }
.nw-alert { background:#fff0f4 !important;border:1px solid #efcbd7;color:#7f1f38 !important; }
.nw-info *, .nw-success *, .nw-alert * { opacity:1 !important; }
.nw-info *, .nw-info b { color:#24517f !important; }
.nw-success *, .nw-success b { color:#126d55 !important; }
.nw-alert *, .nw-alert b { color:#7f1f38 !important; }

/* ---------- Home ---------- */
.nw-hero {
 position:relative;overflow:hidden;min-height:410px;border:1px solid #cfe1f5;border-radius:18px;
 padding:2.35rem 2.55rem;background:radial-gradient(circle at 79% 28%,rgba(77,158,255,.19),transparent 28%),
 linear-gradient(135deg,#f2f8ff 0%,#eef6ff 55%,#f5f6ff 100%);box-shadow:0 12px 32px rgba(34,92,150,.06);
}
.nw-hero-badge { display:inline-flex;align-items:center;gap:.45rem;padding:.45rem .75rem;border-radius:999px;background:#e5f1ff;color:#155fb9 !important;font-size:.75rem;font-weight:800; }
.nw-hero h1 { color:#102d55 !important;font-size:3.25rem;line-height:1.02;margin:1rem 0 .8rem;letter-spacing:-.05em;max-width:690px; }
.nw-hero h2 { color:#1469e8 !important; }
.nw-hero p { color:#587292 !important;font-size:1rem;line-height:1.55;max-width:590px; }
.nw-gradient { background:linear-gradient(90deg,#1469e8,#12a7a0);-webkit-background-clip:text;background-clip:text;color:transparent !important; }
.nw-hero-art { position:absolute;right:1%;top:0;width:43%;height:100%;pointer-events:none; }
.nw-head-silhouette { position:absolute;right:18%;top:10%;width:240px;height:310px;border-radius:52% 48% 45% 42%;background:radial-gradient(circle at 55% 30%,rgba(52,140,242,.42),rgba(91,124,224,.13) 58%,transparent 72%); }
.nw-brain { position:absolute;right:25%;top:15%;font-size:7rem;opacity:.5; }
.nw-wave { position:absolute;right:0;top:51%;width:76%;height:80px;border-top:3px solid rgba(20,105,232,.28);transform:skewY(-5deg); }
.nw-quote { position:absolute;right:5%;top:61%;width:190px;color:#397bd1 !important;font-family:Georgia,serif;font-style:italic;font-size:1.3rem;line-height:1.15;transform:rotate(-3deg); }
.nw-home-actions { margin-top:-2.7rem;position:relative;z-index:2; }
.nw-feature-mini { text-align:center;padding:.7rem .45rem; }
.nw-feature-mini .circle { margin:0 auto .45rem;width:46px;height:46px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:#e1f7f6;color:#0b8f91 !important;font-size:1.2rem; }
.nw-feature-mini strong { display:block;color:#12355d !important;font-size:.78rem; }
.nw-feature-mini span { color:#6b809d !important;font-size:.7rem; }
.nw-how { background:#fff !important;border:1px solid var(--nw-line);border-radius:18px;padding:1.3rem 1.35rem;margin:1.2rem 0 1.45rem;box-shadow:0 10px 28px rgba(21,58,100,.07); }
.nw-step { display:flex;gap:.8rem;align-items:flex-start; }
.nw-step h4 { margin:0;color:#12355d !important;font-size:1rem; }
.nw-step p { margin:.25rem 0 0;color:#60789a !important;font-size:.84rem;line-height:1.4; }
.nw-arrow { color:#9ab4d5 !important;font-size:1.7rem;text-align:center;padding-top:.3rem; }

/* ---------- Results / report ---------- */
.nw-result-hero { color:#fff !important;border-radius:18px;padding:1.35rem 1.45rem;margin-bottom:1rem;background:linear-gradient(135deg,#102f4c,#1769a8);box-shadow:0 10px 24px rgba(18,66,110,.13); }
.nw-result-hero * { color:#fff !important; }
.nw-result-hero .label { color:#cde7ff !important;font-size:.72rem;font-weight:850;letter-spacing:.13em; }
.nw-result-hero .value { color:#fff !important;font-size:2.05rem;font-weight:850;margin-top:.2rem; }
.nw-result-hero .note { color:#dcecff !important;margin-top:.3rem;line-height:1.45; }
.nw-stat-card { background:#fff !important;border:1px solid var(--nw-line);border-radius:16px;padding:1rem;height:100%;box-shadow:0 7px 20px rgba(25,55,100,.04); }
.nw-stat-card .label { color:#657c9b !important;font-size:.78rem; } .nw-stat-card .value { color:#12355d !important;font-size:1.7rem;font-weight:850;margin-top:.22rem; } .nw-stat-card .sub { color:#8295ad !important;font-size:.72rem;margin-top:.1rem; }
.nw-report { background:#fff !important;border:1px solid #cbdced;border-radius:18px;padding:2rem;box-shadow:0 14px 35px rgba(25,55,100,.08);color:#17375f !important; }
.nw-report * { opacity:1 !important; }
.nw-report-title { text-align:center;color:#102f55 !important;font-size:1.7rem;font-weight:850; }
.nw-report-sub { text-align:center;color:#617a9a !important;margin:.3rem 0 1.5rem; }
.nw-report-section { border-top:1px solid #dce7f2;padding-top:1.15rem;margin-top:1.2rem; }
.nw-report-section h4 { color:#183b63 !important;margin:0 0 .7rem;font-size:1.1rem; }
.nw-report-table { width:100%;border-collapse:collapse;color:#17375f !important; }
.nw-report-table th,.nw-report-table td { padding:.62rem .68rem;border-bottom:1px solid #dfe8f1;text-align:left;font-size:.86rem;color:#294765 !important;background:#fff !important; }
.nw-report-table th { color:#15395f !important;background:#edf5fc !important;font-weight:800; }
.nw-report-table tr:nth-child(even) td { background:#fbfdff !important; }
.nw-report-foot { margin-top:1.5rem;padding:1rem;background:#fff8d8 !important;border:1px solid #eadb89;border-radius:12px;color:#604d00 !important;font-size:.82rem;line-height:1.55; }
.nw-report-foot * { color:#604d00 !important; }
.nw-transcript { background:#11263d !important;border:1px solid #294866;border-radius:15px;padding:1.25rem;color:#f4f8ff !important;line-height:1.7;font-size:.95rem;white-space:pre-wrap;word-break:break-word; }
.nw-transcript * { color:#f4f8ff !important; }
.nw-feature-explain { background:#f8fbff !important;border:1px solid #d8e6f4;border-radius:14px;padding:1rem;color:#294765 !important;line-height:1.5; }
.nw-feature-explain strong { color:#15395f !important; }

/* ---------- FINAL UI CONTRAST PATCH ---------- */
/* Keep the clinical/technology theme, but make every native Streamlit control
   explicitly light with dark text. This prevents browser/theme inheritance
   from producing white text on white controls. */
:root { color-scheme: light !important; }
.stApp, .stApp * { --nw-control-text:#173a63; }

/* Main content typography */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div { }

/* Selectbox — keep the model selector fully visible and interactive. */
[data-testid="stSelectbox"] { opacity:1 !important; }
[data-testid="stSelectbox"] label,
[data-testid="stSelectbox"] label p,
[data-testid="stSelectbox"] [data-testid="stWidgetLabel"] p {
    color:#173a63 !important;
    -webkit-text-fill-color:#173a63 !important;
    opacity:1 !important;
    font-weight:800 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] {
    background:#ffffff !important;
    opacity:1 !important;
    border-radius:12px !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    min-height:48px !important;
    background:#ffffff !important;
    border:1.5px solid #9fc4ee !important;
    border-radius:12px !important;
    box-shadow:0 2px 8px rgba(30,80,140,.06) !important;
    opacity:1 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover {
    border-color:#3f84dc !important;
    box-shadow:0 4px 12px rgba(20,105,232,.10) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] * {
    color:#173a63 !important;
    -webkit-text-fill-color:#173a63 !important;
    opacity:1 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] svg {
    fill:#245b93 !important;
    opacity:1 !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="menu"] ul,
[role="listbox"] {
    background:#ffffff !important;
    opacity:1 !important;
}
[data-baseweb="menu"] li,
[role="option"] {
    background:#ffffff !important;
    color:#173a63 !important;
    -webkit-text-fill-color:#173a63 !important;
    opacity:1 !important;
}
[data-baseweb="menu"] li:hover,
[role="option"]:hover,
[aria-selected="true"] {
    background:#eaf3ff !important;
    color:#0d4f96 !important;
    -webkit-text-fill-color:#0d4f96 !important;
}

/* File uploader */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p,
[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] * {
    color:#173a63 !important;
    -webkit-text-fill-color:#173a63 !important;
    opacity:1 !important;
    visibility:visible !important;
}
[data-testid="stFileUploaderDropzone"] {
    background:#ffffff !important;
    border:1.5px dashed #9fc4ee !important;
    border-radius:14px !important;
}
[data-testid="stFileUploaderDropzone"] button {
    color:#1454a0 !important;
    -webkit-text-fill-color:#1454a0 !important;
    background:#eaf3ff !important;
    border:1px solid #c8dcf4 !important;
}

/* Audio player remains native, but its surrounding spacing is clean. */
[data-testid="stAudio"] { margin:.55rem 0 .65rem !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    opacity:1 !important;
    font-weight:750 !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid*="baseButton-primary"] {
    color:#ffffff !important;
    -webkit-text-fill-color:#ffffff !important;
}
.stButton > button[kind="primary"] *,
.stButton > button[data-testid*="baseButton-primary"] * {
    color:#ffffff !important;
    -webkit-text-fill-color:#ffffff !important;
}

/* Native text areas / inputs */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
    background:#ffffff !important;
    color:#173a63 !important;
    -webkit-text-fill-color:#173a63 !important;
    opacity:1 !important;
}

/* Make the screening heading visually attach to the uploader without an
   empty wrapper/card. */
.nw-screening-heading {
    background:#ffffff;
    border:1px solid #d4e4f4;
    border-radius:16px 16px 0 0;
    padding:1.05rem 1.2rem .75rem;
    margin-top:.25rem;
    margin-bottom:0;
}
.nw-screening-heading h3 {
    color:#12355d !important;
    margin:0 0 .32rem !important;
    font-size:1.32rem !important;
}
.nw-screening-heading p {
    color:#5b7392 !important;
    margin:0 !important;
    line-height:1.5 !important;
}

/* Native dataframe/table text */
[data-testid="stDataFrame"] { color:#173a63 !important; opacity:1 !important; }

/* ---------- Native Streamlit widgets: explicit contrast ---------- */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p,
[data-testid="stTextArea"] label,
[data-testid="stTextArea"] label p,
[data-testid="stSelectbox"] label,
[data-testid="stSelectbox"] label p {
 color:#18385f !important;font-weight:700 !important;opacity:1 !important;
}

/* File uploader */
[data-testid="stFileUploader"] section { background:#fff !important;border:1px solid #cddfee !important;border-radius:14px !important;opacity:1 !important; }
[data-testid="stFileUploaderDropzone"] { background:#f8fbff !important;border:1.5px dashed #a9c8e9 !important;border-radius:14px !important;opacity:1 !important; }
[data-testid="stFileUploaderDropzone"] * { color:#24476f !important;opacity:1 !important;visibility:visible !important; }
[data-testid="stFileUploaderDropzone"] button { background:#eaf3ff !important;color:#1454a0 !important;border:1px solid #c8dcf4 !important; }
[data-testid="stFileUploaderDropzone"] small { color:#5d7697 !important; }

/* Text areas and text inputs */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
 background:#fff !important;color:#18385f !important;-webkit-text-fill-color:#18385f !important;
 border:1px solid #bfd3ea !important;border-radius:12px !important;opacity:1 !important;
 font-size:1rem !important;line-height:1.6 !important;
}
[data-testid="stTextArea"] textarea::placeholder,
[data-testid="stTextInput"] input::placeholder { color:#7890ae !important;-webkit-text-fill-color:#7890ae !important;opacity:1 !important; }

/* Selectbox / dropdown */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
 background:#fff !important;color:#18385f !important;border:1px solid #bfd3ea !important;opacity:1 !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] span { color:#18385f !important;opacity:1 !important; }
[data-testid="stSelectbox"] div[data-baseweb="select"] svg { fill:#35628f !important; }
[data-baseweb="popover"], [data-baseweb="menu"] { background:#fff !important; }
[data-baseweb="popover"] *, [data-baseweb="menu"] * { color:#18385f !important;opacity:1 !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
 min-height:43px !important;border-radius:11px !important;font-weight:750 !important;
 border:1px solid #c9daec !important;background:#fff !important;color:#173b67 !important;
 -webkit-text-fill-color:#173b67 !important;opacity:1 !important;
}
.stButton > button *, .stDownloadButton > button * { color:#173b67 !important;-webkit-text-fill-color:#173b67 !important;opacity:1 !important; }
.stButton > button[kind="primary"], .stButton > button[data-testid*="baseButton-primary"] {
 background:linear-gradient(135deg,#1469e8,#246fe2) !important;border-color:#1469e8 !important;color:#fff !important;-webkit-text-fill-color:#fff !important;
}
.stButton > button[kind="primary"] *, .stButton > button[data-testid*="baseButton-primary"] * { color:#fff !important;-webkit-text-fill-color:#fff !important; }
.stDownloadButton > button { background:#102f55 !important;border-color:#102f55 !important;color:#fff !important;-webkit-text-fill-color:#fff !important; }
.stDownloadButton > button * { color:#fff !important;-webkit-text-fill-color:#fff !important; }
.stDownloadButton > button:disabled { background:#e8eef6 !important;border-color:#d4dfec !important;color:#60789a !important;-webkit-text-fill-color:#60789a !important;opacity:1 !important; }
.stDownloadButton > button:disabled * { color:#60789a !important;-webkit-text-fill-color:#60789a !important; }

/* Alerts / expanders */
[data-testid="stAlert"] { opacity:1 !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] div, [data-testid="stAlert"] span { color:#18385f !important;opacity:1 !important; }
[data-testid="stExpander"] { background:#fff !important;border:1px solid #d3e2f1 !important;border-radius:12px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color:#18385f !important;opacity:1 !important; }

/* Metrics */
[data-testid="stMetric"] { background:#fff !important;border:1px solid #d3e2f1 !important;border-radius:14px !important;padding:1rem !important; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color:#60789a !important;opacity:1 !important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color:#173b67 !important;opacity:1 !important; }

/* Tables */
[data-testid="stDataFrame"] { border:1px solid #d3e2f1 !important;border-radius:12px !important;overflow:hidden !important;background:#fff !important; }

/* Code blocks */
[data-testid="stCodeBlock"] { background:#eef3f8 !important;border:1px solid #d4e0ec !important; }

/* Audio */
audio { width:100%;border-radius:10px; }

@media(max-width:900px){
 .block-container{padding-left:1rem !important;padding-right:1rem !important;}
 .nw-hero{padding:1.7rem 1.35rem;min-height:520px;}
 .nw-hero h1{font-size:2.45rem;}
 .nw-hero-art{opacity:.32;width:75%;}
 .nw-top-links,.nw-date{display:none;}
}
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers / data
# -----------------------------------------------------------------------------
@st.cache_resource
def load_project_config() -> dict:
    path = CONFIG_PATH if CONFIG_PATH.exists() else ROOT_CONFIG_PATH
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@st.cache_resource
def load_artifacts(config: dict):
    return load_inference_artifacts(config)


def safe_get(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


def pretty_model(name: str) -> str:
    return str(name).replace("_", " ").title()


def prediction_class(result) -> str:
    value = safe_get(result, "predicted_class")
    if value:
        return str(value)
    label = safe_get(result, "predicted_label")
    return "dementia_pattern" if label == 1 else "no_dementia_pattern"


def prediction_is_dementia(result) -> bool:
    label = safe_get(result, "predicted_label")
    if label is not None:
        return int(label) == 1
    value = prediction_class(result).lower()
    return "dementia" in value and "no_dementia" not in value


def format_classification(result) -> str:
    return "Dementia-pattern" if prediction_is_dementia(result) else "No-dementia-pattern"


def feature_group_rows(result) -> list[dict[str, str]]:
    groups = safe_get(result, "feature_groups_used", {}) or {}
    aliases = [
        ("Acoustic", "acoustic"),
        ("Temporal / Prosodic", "temporal"),
        ("Linguistic", "linguistic"),
        ("Semantic", "semantic"),
    ]
    return [{"Feature group": label, "Status": "Used" if groups.get(key, False) else "Not used"} for label, key in aliases]


def show_topbar() -> None:
    now = datetime.now().strftime("%d %b %Y, %I:%M %p")
    st.markdown(
        f'<div class="nw-topbar"><div class="nw-brand"><span class="nw-brand-icon">🧠</span>NeuroWatch AI</div>'
        f'<div style="display:flex;align-items:center;gap:1.2rem;"><div class="nw-top-links">Speech &nbsp;•&nbsp; AI &nbsp;•&nbsp; Insights &nbsp;•&nbsp; Research</div><div class="nw-date">▣ &nbsp; {now}</div></div></div>',
        unsafe_allow_html=True,
    )

def show_disclaimer() -> None:
    st.markdown('<div class="nw-disclaimer">RESEARCH SCREENING ONLY — NOT A MEDICAL DIAGNOSIS</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="nw-disclaimer-sub">{html.escape(get_disclaimer())}</div>', unsafe_allow_html=True)


def show_page_intro(kicker: str, title: str, subtitle: str, disclaimer: bool = True) -> None:
    show_topbar()
    st.markdown(
        f'<div class="nw-page-head"><div class="eyebrow">{html.escape(kicker.upper())}</div>'
        f'<h2>{html.escape(title)}</h2><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )
    if disclaimer:
        show_disclaimer()


def request_page(page: str) -> None:
    # Do not mutate the radio widget's own session_state key. The requested page
    # is consumed on the next rerun, avoiding WidgetAlreadyInstantiatedError.
    st.session_state["requested_page"] = page


def clear_screening() -> None:
    for key in ["prediction_result", "uploaded_name"]:
        st.session_state.pop(key, None)


# -----------------------------------------------------------------------------
# Home
# -----------------------------------------------------------------------------
def show_home() -> None:
    show_topbar()
    st.markdown(
        """
        <div class="nw-hero">
            <div class="nw-hero-badge">🧪 &nbsp; Research Prototype</div>
            <h1>NeuroWatch <span class="nw-gradient">AI</span></h1>
            <h2 style="color:#1469e8;font-size:1.35rem;max-width:620px;margin:.2rem 0 .9rem;">
                Explainable Speech-Based<br>Cognitive Decline Screening
            </h2>
            <p>An AI-powered research prototype that analyzes speech and language patterns to identify potential signals of cognitive decline, with explainable predictions.</p>
            <div class="nw-hero-art">
                <div class="nw-head-silhouette"></div><div class="nw-brain">🧠</div>
                <div class="nw-wave"></div><div class="nw-quote">“Early insights.<br>A kinder tomorrow.”</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    show_disclaimer()

    fcols = st.columns(4)
    mini = [
        ("💬", "Speech & Language", "Intelligence"),
        ("✦", "Explainable AI", "SHAP"),
        ("▣", "Multiple ML Models", "XGBoost, LightGBM, LR"),
        ("🛡️", "Research Focus", "Not a medical diagnosis"),
    ]
    for col,(icon,title,sub) in zip(fcols,mini):
        with col:
            st.markdown(f'<div class="nw-feature-mini"><div class="circle">{icon}</div><strong>{title}</strong><span>{sub}</span></div>',unsafe_allow_html=True)

    a,b,c=st.columns([1.25,.5,1.25])
    with a:
        st.button("▶  Start Screening  →",type="primary",use_container_width=True,on_click=request_page,args=("Audio Screening",))
    with c:
        st.button("ⓘ  Learn More",use_container_width=True,on_click=request_page,args=("About",))

    st.markdown('<div class="nw-section"><h3>What NeuroWatch AI provides</h3></div>',unsafe_allow_html=True)
    cards=[
        ("👥","Speech Analysis","Measures acoustic and temporal speech characteristics and uses available language and semantic information." ,""),
        ("🧠","Explainable Results","Uses SHAP to show which measured features influenced an individual model prediction.","teal"),
        ("▣","Multiple ML Models","The project contains trained XGBoost, LightGBM and Logistic Regression models for comparison.","purple"),
        ("🛡️","Research Prototype","Designed for academic and research exploration. Results are not a medical diagnosis.","orange"),
    ]
    cols=st.columns(4)
    for col,(icon,title,text,tone) in zip(cols,cards):
        with col:
            st.markdown(f'<div class="nw-card"><div class="nw-icon {tone}">{icon}</div><h3>{title}</h3><p>{text}</p></div>',unsafe_allow_html=True)

    st.markdown('<div class="nw-section"><h3>How it works</h3></div>',unsafe_allow_html=True)
    cols=st.columns([1,.12,1,.12,1,.12,1])
    steps=[
        ("1","Upload speech recording","Provide a clear WAV audio file."),
        ("2","Audio preprocessing","Prepare the recording and extract speech features."),
        ("3","AI model prediction","Run one selected trained model on the extracted features."),
        ("4","Explainable results","View prediction, key features, transcript and report."),
    ]
    for i,(num,title,text) in enumerate(steps):
        with cols[i*2]:
            st.markdown(f'<div class="nw-step"><div class="nw-icon">{num}</div><div><h4>{title}</h4><p>{text}</p></div></div>',unsafe_allow_html=True)
        if i<3:
            with cols[i*2+1]: st.markdown('<div class="nw-arrow">→</div>',unsafe_allow_html=True)

    st.markdown('<div class="nw-alert"><b>This is a research prototype and not a medical diagnosis.</b><br>Results should not be used to diagnose, treat, or make medical decisions. Please consult a qualified healthcare professional for proper assessment.</div>',unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Screening pipeline
# -----------------------------------------------------------------------------
def run_screening(uploaded_file, model_name: str | None = None) -> None:
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = Path(temp_file.name)

        config = dict(load_project_config())
        if model_name:
            # Copy nested modeling configuration so the cached base config is not
            # mutated globally between model selections.
            config["modeling"] = dict(config.get("modeling", {}))
            config["modeling"]["inference_model"] = model_name

        with st.spinner("Analyzing speech • extracting features • generating explanation…"):
            artifacts = load_artifacts(config)
            result = predict_single_recording(temp_path, artifacts, config)

        st.session_state["prediction_result"] = result
        st.session_state["uploaded_name"] = uploaded_file.name
        st.success("Analysis completed successfully. Your screening results are ready.")
    except Exception as exc:
        st.error("The recording could not be analyzed.")
        st.markdown('<div class="nw-alert"><b>What happened?</b><br>The audio was received, but the inference pipeline returned an error. Check the terminal for the detailed traceback.</div>', unsafe_allow_html=True)
        st.exception(exc)
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass


def show_audio_screening() -> None:
    show_page_intro("Screening", "Start a Screening", "Upload a speech recording and run the trained NeuroWatch AI analysis pipeline.")

    left, right = st.columns([1.45, .7])
    with left:
        st.markdown('<div class="nw-screening-heading"><h3>Speech recording</h3><p>Upload a clear WAV recording with minimal background noise.</p></div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Choose a WAV file", type=["wav"], help="Supported input: WAV. Maximum upload size follows your Streamlit configuration.")

        if uploaded_file is not None:
            st.audio(uploaded_file, format="audio/wav")
            st.markdown(f'<div class="nw-success"><b>Audio loaded</b><br>{html.escape(uploaded_file.name)} &nbsp;•&nbsp; {uploaded_file.size / 1024:.1f} KB</div>', unsafe_allow_html=True)

            config = load_project_config()
            configured_model = str(config.get("modeling", {}).get("inference_model", "xgboost")).lower()
            candidates = [
                ("xgboost", "XGBoost"),
                ("lightgbm", "LightGBM"),
                ("logistic_regression", "Logistic Regression"),
            ]
            available = [(k, label) for k, label in candidates if (MODELS_DIR / f"{k}_final.joblib").exists()]
            if not available:
                available = [(configured_model, pretty_model(configured_model))]
            keys = [k for k, _ in available]
            labels = {k: label for k, label in available}
            default_index = keys.index(configured_model) if configured_model in keys else 0

            selected_model = st.selectbox(
                "Model for this screening",
                keys,
                index=default_index,
                format_func=lambda x: labels.get(x, pretty_model(x)),
                key="screening_model_selector",
                disabled=False,
                help="All available trained models can be used independently. The selected model generates this screening result; this is not an ensemble.",
            )
            st.markdown('<div class="nw-info"><b>How model selection works</b><br>XGBoost, LightGBM and Logistic Regression are trained models in the project. Choose one to generate the individual screening result. The model-performance page shows their separate evaluation results.</div>', unsafe_allow_html=True)

            a, b = st.columns([3, 1])
            with a:
                if st.button("Run NeuroWatch AI Screening", type="primary", use_container_width=True):
                    run_screening(uploaded_file, selected_model)
            with b:
                if st.button("Clear", use_container_width=True):
                    clear_screening()
                    st.rerun()
        else:
            st.markdown('<div class="nw-info">Upload a WAV speech recording to begin.</div>', unsafe_allow_html=True)

    with right:
        st.markdown(
            '<div class="nw-card"><div class="nw-icon teal">🔒</div><h3>Before you begin</h3>'
            '<p>Use a clear speech recording and avoid strong background noise.</p>'
            '<br><p><b>What happens next?</b><br>Audio → feature extraction → model prediction → SHAP explanation → report.</p>'
            '<br><p><b>Input format</b><br>WAV audio</p></div>',
            unsafe_allow_html=True,
        )

    result = st.session_state.get("prediction_result")
    if result is not None:
        st.markdown('<div class="nw-section"><h3>Latest screening result</h3></div>', unsafe_allow_html=True)
        show_prediction(result)


# -----------------------------------------------------------------------------
# Prediction
# -----------------------------------------------------------------------------
def show_prediction(result) -> None:
    probability = float(safe_get(result, "probability_dementia_pattern", 0.0) or 0.0)
    probability = max(0.0, min(1.0, probability))
    no_probability = 1.0 - probability
    classification = format_classification(result)
    model_name = pretty_model(safe_get(result, "model_name", "Unknown"))

    note = (
        "The selected trained model produced a dementia-pattern classification for this recording."
        if prediction_is_dementia(result)
        else "The selected trained model produced a no-dementia-pattern classification for this recording."
    )
    st.markdown(f'<div class="nw-result-hero"><div class="label">MODEL OUTPUT</div><div class="value">{html.escape(classification)}</div><div class="note">{html.escape(note)}</div></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    stats = [
        ("Dementia-pattern output", f"{probability * 100:.2f}%", "Model classification output"),
        ("No-dementia-pattern output", f"{no_probability * 100:.2f}%", "Complementary model output"),
        ("Model used", model_name, "Selected trained model"),
    ]
    for col, (label, value, sub) in zip((c1, c2, c3), stats):
        with col:
            st.markdown(f'<div class="nw-stat-card"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(value)}</div><div class="sub">{html.escape(sub)}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="nw-small" style="margin-top:.65rem;">These percentages are model classification outputs, not clinical probabilities and not a diagnosis.</div>', unsafe_allow_html=True)

    st.markdown('<div class="nw-section"><h3>Speech feature groups used</h3></div>', unsafe_allow_html=True)
    group_df = pd.DataFrame(feature_group_rows(result))
    st.dataframe(group_df, use_container_width=True, hide_index=True)
    st.markdown('<div class="nw-small">“Used” means that the inference pipeline supplied features from that group to the model. A group marked “Not used” does not mean the pipeline failed; it means that group was not part of this prediction input.</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Transcript
# -----------------------------------------------------------------------------
def show_transcript() -> None:
    show_page_intro("Analysis", "Speech Transcript", "Review the speech-to-text output generated from the analyzed recording.")
    result = st.session_state.get("prediction_result")
    if result is None:
        st.markdown('<div class="nw-info">Run an audio screening first. The transcript will appear here after analysis.</div>', unsafe_allow_html=True)
        return
    transcript = str(safe_get(result, "transcript", "") or "").strip()
    if not transcript:
        st.markdown('<div class="nw-alert"><b>No transcript available.</b><br>The transcription component did not return text for this recording.</div>', unsafe_allow_html=True)
        return

    st.markdown('<div class="nw-section"><h3>Generated transcript</h3></div>', unsafe_allow_html=True)
    # A native text area keeps long transcripts scrollable and selectable while
    # explicit CSS above guarantees dark text on the white input background.
    st.text_area("Transcript", transcript, height=330, label_visibility="collapsed")

    words = len(transcript.split())
    chars = len(transcript)
    sentences = sum(1 for x in transcript.replace("!", ".").replace("?", ".").split(".") if x.strip())
    c1, c2, c3 = st.columns(3)
    c1.metric("Words", words)
    c2.metric("Characters", chars)
    c3.metric("Sentences", sentences)


# -----------------------------------------------------------------------------
# Explainability
# -----------------------------------------------------------------------------
def friendly_feature(feature: str) -> tuple[str, str]:
    f = feature.lower()
    if "mfcc" in f:
        return "MFCC (speech spectrum)", "Represents the overall spectral shape of speech sounds. It is commonly used to describe how speech energy is distributed across frequencies."
    if "spectral_contrast" in f:
        return "Spectral contrast", "Measures the difference between stronger and weaker frequency regions in the speech signal."
    if "spectral_centroid" in f:
        return "Spectral centroid", "Indicates the centre of the signal's frequency energy and is related to the perceived brightness of a sound."
    if "pause_rate" in f:
        return "Pause rate", "Measures how frequently pauses occur in the recording."
    if "pause_duration" in f:
        return "Pause duration", "Describes the length or variability of pauses in speech."
    if "voiced_fraction" in f:
        return "Voiced fraction", "Represents the proportion of the recording classified as voiced speech rather than silence or unvoiced segments."
    if "speech_to_silence" in f:
        return "Speech-to-silence ratio", "Compares the amount of time spent speaking with the amount of time spent in silence."
    if "speech_duration" in f:
        return "Speech duration", "Measures the amount of time classified as speech."
    if "silence_duration" in f:
        return "Silence duration", "Measures the amount of time classified as silence."
    if "semantic_embedding" in f:
        return "Semantic embedding feature", "Numerically summarizes patterns in the meaning/content representation generated from the transcript."
    if "semantic" in f:
        return "Semantic feature", "Captures characteristics related to the meaning and content of the transcript."
    if "word_count" in f:
        return "Word count", "Counts the number of words detected in the transcript."
    if "sentence" in f:
        return "Sentence feature", "Describes a sentence-level characteristic of the transcript."
    return feature.replace("_", " ").title(), "A speech-derived numerical feature supplied to the trained machine-learning model."


def show_explainability() -> None:
    show_page_intro("Explainable AI", "Why did the model produce this output?", "SHAP helps show which measured speech features influenced this individual prediction.")
    result = st.session_state.get("prediction_result")
    if result is None:
        st.markdown('<div class="nw-info">Run an audio screening first. Explainability results will appear here after analysis.</div>', unsafe_allow_html=True)
        return

    contributions = safe_get(result, "top_contributing_features", {}) or {}
    if not contributions:
        st.markdown('<div class="nw-alert"><b>SHAP explanation unavailable.</b><br>The screening result is available, but this individual prediction does not contain SHAP contribution values.</div>', unsafe_allow_html=True)
        return

    rows = []
    for feature, raw in contributions.items():
        value = float(raw)
        name, meaning = friendly_feature(str(feature))
        rows.append({
            "Feature": name,
            "Raw feature": str(feature),
            "SHAP value": value,
            "Absolute impact": abs(value),
            "Direction": "Toward dementia-pattern" if value > 0 else "Toward no-dementia-pattern",
            "Meaning": meaning,
        })
    df = pd.DataFrame(rows).sort_values("Absolute impact", ascending=False).reset_index(drop=True)

    st.markdown(
        '<div class="nw-success"><b>How to read SHAP:</b><br>'
        'A positive value pushes this model output toward the dementia-pattern class. '
        'A negative value pushes it toward the no-dementia-pattern class. '
        'A larger absolute value means a stronger contribution to this particular prediction.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nw-section"><h3>Top contributing speech features</h3></div>', unsafe_allow_html=True)
    display_df = df[["Feature", "SHAP value", "Absolute impact", "Direction"]].copy()
    display_df["SHAP value"] = display_df["SHAP value"].map(lambda x: f"{x:+.4f}")
    display_df["Absolute impact"] = display_df["Absolute impact"].map(lambda x: f"{x:.4f}")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="nw-section"><h3>What do these features mean?</h3></div>', unsafe_allow_html=True)
    for _, row in df.iterrows():
        direction_class = "nw-pill-red" if row["SHAP value"] > 0 else "nw-pill-green"
        direction = html.escape(row["Direction"])
        st.markdown(
            f'<div class="nw-feature-explain" style="margin-bottom:.65rem;">'
            f'<strong>{html.escape(row["Feature"])}</strong> '
            f'<span class="nw-pill {direction_class}">{direction}</span><br>'
            f'<span style="font-size:.86rem;">{html.escape(row["Meaning"])}</span><br>'
            f'<span class="nw-small">SHAP value: {row["SHAP value"]:+.4f}</span></div>',
            unsafe_allow_html=True,
        )

    chart_df = df.set_index("Feature")[["Absolute impact"]]
    st.markdown('<div class="nw-section"><h3>Relative feature impact</h3></div>', unsafe_allow_html=True)
    st.bar_chart(chart_df, use_container_width=True)
    st.markdown('<div class="nw-small">SHAP explains model behaviour for this recording. It does not establish that a feature is medically diagnostic or causally responsible for cognitive decline.</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Model performance
# -----------------------------------------------------------------------------
def _load_cv_results() -> dict | None:
    if not RESULTS_PATH.exists():
        return None
    try:
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        st.error(f"Could not read model performance results: {exc}")
        return None


def _model_names(results: dict) -> list[str]:
    return [name for name in ["xgboost", "lightgbm", "logistic_regression"] if isinstance(results.get(name), dict)]


def _aggregate_model_metrics(model_data: dict) -> dict[str, float]:
    folds = model_data.get("fold_metrics", [])
    metric_names = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "pr_auc"]
    out: dict[str, float] = {}
    for metric in metric_names:
        values = [float(f[metric]) for f in folds if isinstance(f, dict) and isinstance(f.get(metric), (int, float))]
        if values:
            out[f"{metric}_mean"] = sum(values) / len(values)
            out[f"{metric}_std"] = float(pd.Series(values).std(ddof=1)) if len(values) > 1 else 0.0
    return out


def _aggregate_confusion_matrix(model_data: dict) -> list[list[int]] | None:
    matrices = [f.get("confusion_matrix") for f in model_data.get("fold_metrics", []) if isinstance(f, dict) and isinstance(f.get("confusion_matrix"), list)]
    valid = [m for m in matrices if len(m) == 2 and all(isinstance(row, list) and len(row) == 2 for row in m)]
    if not valid:
        return None
    total = [[0, 0], [0, 0]]
    for matrix in valid:
        for i in range(2):
            for j in range(2):
                total[i][j] += int(matrix[i][j])
    return total


def show_model_performance() -> None:
    show_page_intro("Model Evaluation", "Model Performance", "Understand how the three trained models behaved during Stage 5 cross-validation.")
    results = _load_cv_results()
    if results is None:
        st.markdown('<div class="nw-alert">Stage 5 cross-validation results were not found. Expected file: <b>outputs/metrics/stage5_cv_results.json</b>.</div>', unsafe_allow_html=True)
        return
    models = _model_names(results)
    if not models:
        st.markdown('<div class="nw-alert">No model evaluation results were found in stage5_cv_results.json.</div>', unsafe_allow_html=True)
        return

    n_folds = results.get("n_folds", "?")
    st.markdown(f'<div class="nw-success"><b>Evaluation loaded:</b> {n_folds}-fold cross-validation. These are evaluation results from the project dataset, not clinical validation results.</div>', unsafe_allow_html=True)

    comparison_rows = []
    for model in models:
        agg = _aggregate_model_metrics(results[model])
        comparison_rows.append({
            "Model": pretty_model(model),
            "Accuracy": agg.get("accuracy_mean"),
            "Precision": agg.get("precision_mean"),
            "Recall / Sensitivity": agg.get("recall_sensitivity_mean"),
            "Specificity": agg.get("specificity_mean"),
            "F1 Score": agg.get("f1_mean"),
            "ROC-AUC": agg.get("roc_auc_mean"),
            "PR-AUC": agg.get("pr_auc_mean"),
        })
    comparison_df = pd.DataFrame(comparison_rows)

    st.markdown('<div class="nw-section"><h3>Model comparison</h3></div>', unsafe_allow_html=True)
    st.dataframe(comparison_df.style.format({c: "{:.3f}" for c in comparison_df.columns if c != "Model"}), use_container_width=True, hide_index=True)
    st.markdown('<div class="nw-small">Each value is the mean across the cross-validation folds. The standard deviation is shown below for context; a large spread means performance varied between folds.</div>', unsafe_allow_html=True)

    metric_cards = [
        ("Accuracy", "Overall proportion of correct predictions."),
        ("Precision", "Among recordings predicted as dementia-pattern, the proportion that were actually positive."),
        ("Recall / Sensitivity", "Among actual dementia-pattern recordings, the proportion detected by the model."),
        ("Specificity", "Among actual no-dementia recordings, the proportion correctly identified."),
        ("F1 Score", "Balances precision and recall into one score."),
        ("ROC-AUC", "Measures separation of the two classes across thresholds."),
        ("PR-AUC", "Summarizes the precision-recall trade-off."),
    ]
    st.markdown('<div class="nw-section"><h3>What do these numbers mean?</h3></div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for i, (name, desc) in enumerate(metric_cards):
        with cols[i % 4]:
            st.markdown(f'<div class="nw-card" style="margin-bottom:.8rem;min-height:120px;"><h3>{name}</h3><p>{desc}</p></div>', unsafe_allow_html=True)

    metric_options = ["Accuracy", "Precision", "Recall / Sensitivity", "Specificity", "F1 Score", "ROC-AUC", "PR-AUC"]
    metric_choice = st.selectbox("Metric to visualize", metric_options)
    metric_keys = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall / Sensitivity": "recall_sensitivity",
        "Specificity": "specificity",
        "F1 Score": "f1",
        "ROC-AUC": "roc_auc",
        "PR-AUC": "pr_auc",
    }
    selected_key = metric_keys[metric_choice]
    plot_rows = []
    for model in models:
        agg = _aggregate_model_metrics(results[model])
        mean = agg.get(f"{selected_key}_mean")
        if mean is not None:
            plot_rows.append((pretty_model(model), mean, agg.get(f"{selected_key}_std", 0.0)))
    if plot_rows:
        import matplotlib.pyplot as plt

        labels, means, deviations = zip(*plot_rows)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        bars = ax.bar(labels, means, yerr=deviations, capsize=5, color=["#167d9a", "#28a99a", "#5275b8"][:len(labels)], edgecolor="white")
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"Mean {metric_choice} (± 1 SD)")
        ax.set_title(f"{metric_choice} across cross-validation folds")
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        for bar, mean in zip(bars, means):
            ax.annotate(f"{mean:.3f}", (bar.get_x() + bar.get_width() / 2, mean), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.info("No fold metrics are available for this measure.")

    st.markdown('<div class="nw-section"><h3>All model metrics</h3></div>', unsafe_allow_html=True)
    import matplotlib.pyplot as plt
    import numpy as np

    metric_keys_all = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "pr_auc"]
    metric_labels_all = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(metric_labels_all))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 4.4))
    colors = ["#167d9a", "#28a99a", "#5275b8"]
    for i, model in enumerate(models):
        agg = _aggregate_model_metrics(results[model])
        means = [agg.get(f"{key}_mean", np.nan) for key in metric_keys_all]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, means, width, label=pretty_model(model), color=colors[i % len(colors)])
    ax.set_xticks(x, metric_labels_all)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean score")
    ax.set_title("Cross-validation mean by model and metric")
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(models), frameon=False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown('<div class="nw-section"><h3>Fold-by-fold consistency</h3></div>', unsafe_allow_html=True)
    fold_metric = st.selectbox("Metric across folds", metric_options, key="fold_metric_choice")
    fold_key = metric_keys[fold_metric]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, model in enumerate(models):
        folds = results[model].get("fold_metrics", [])
        fold_numbers = [fold.get("fold", j) + 1 for j, fold in enumerate(folds) if isinstance(fold.get(fold_key), (int, float))]
        fold_values = [fold[fold_key] for fold in folds if isinstance(fold.get(fold_key), (int, float))]
        if fold_values:
            ax.plot(fold_numbers, fold_values, marker="o", linewidth=2, label=pretty_model(model), color=colors[i % len(colors)])
    ax.set_xticks(range(1, int(n_folds) + 1) if isinstance(n_folds, int) else None)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cross-validation fold")
    ax.set_ylabel(fold_metric)
    ax.set_title(f"{fold_metric} by fold")
    ax.grid(alpha=.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown('<div class="nw-section"><h3>Evaluation data composition</h3></div>', unsafe_allow_html=True)
    selected_counts_model = st.selectbox("Model for fold composition", models, format_func=pretty_model, key="fold_counts_model")
    count_folds = results[selected_counts_model].get("fold_metrics", [])
    if count_folds:
        fold_labels = [f"Fold {fold.get('fold', i) + 1}" for i, fold in enumerate(count_folds)]
        negatives = [fold.get("n_negative", 0) for fold in count_folds]
        positives = [fold.get("n_positive", 0) for fold in count_folds]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.bar(fold_labels, negatives, label="No-dementia", color="#5275b8")
        ax.bar(fold_labels, positives, bottom=negatives, label="Dementia", color="#28a99a")
        ax.set_ylabel("Evaluation recordings")
        ax.set_title(f"Class counts in {pretty_model(selected_counts_model)} folds")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown('<div class="nw-section"><h3>Dataset feature exploration</h3></div>', unsafe_allow_html=True)
    feature_path = PROJECT_ROOT / "data" / "interim" / "stage5_feature_table.csv"
    if feature_path.exists():
        feature_df = pd.read_csv(feature_path)
        if {"label", "source_group"}.issubset(feature_df.columns):
            label_names = feature_df["label"].map({0: "No-dementia", 1: "Dementia"}).fillna(feature_df["label"].astype(str))
            left, right = st.columns(2)
            with left:
                class_counts = label_names.value_counts().rename_axis("Class").reset_index(name="Recordings")
                st.bar_chart(class_counts.set_index("Class"), use_container_width=True)
                st.caption("Dataset recordings by target class.")
            with right:
                group_counts = feature_df["source_group"].value_counts().rename_axis("Source group").reset_index(name="Recordings")
                st.bar_chart(group_counts.set_index("Source group"), use_container_width=True)
                st.caption("Recording counts by dataset source group.")

            numeric_options = [c for c in ["duration_seconds", "speech_duration_seconds", "silence_duration_seconds", "pause_rate_per_minute", "pitch_f0_mean", "voiced_fraction", "word_count", "type_token_ratio"] if c in feature_df.columns]
            if numeric_options:
                selected_feature = st.selectbox("Speech feature distribution", numeric_options)
                plot_data = feature_df[[selected_feature]].copy()
                plot_data["Class"] = label_names
                plot_data = plot_data.dropna()
                fig, ax = plt.subplots(figsize=(8, 4))
                groups = [plot_data.loc[plot_data["Class"] == name, selected_feature].values for name in ["No-dementia", "Dementia"]]
                names = [name for name, values in zip(["No-dementia", "Dementia"], groups) if len(values)]
                groups = [values for values in groups if len(values)]
                ax.boxplot(groups, tick_labels=names, showfliers=False, patch_artist=True, boxprops={"facecolor": "#cfe8f3"}, medianprops={"color": "#167d9a", "linewidth": 2})
                ax.set_ylabel(selected_feature.replace("_", " "))
                ax.set_title(f"{selected_feature.replace('_', ' ').title()} by target class")
                ax.grid(axis="y", alpha=.2)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.caption("Feature values are descriptive dataset measurements; this chart does not show clinical thresholds.")
    else:
        st.info("The feature table is not available, so dataset exploration charts could not be loaded.")

    st.markdown('<div class="nw-section"><h3>Confusion matrix</h3></div>', unsafe_allow_html=True)
    st.markdown('<div class="nw-info"><b>What is a confusion matrix?</b><br>It counts how the model classified evaluation recordings. The rows are the actual classes; the columns are the model predictions. Correct predictions appear on the diagonal.</div>', unsafe_allow_html=True)
    selected_model = st.selectbox("Model for confusion matrix", models, format_func=pretty_model)
    matrix = _aggregate_confusion_matrix(results[selected_model])
    if matrix is None:
        st.info("No 2×2 confusion matrix was recorded for this model.")
    else:
        cm_df = pd.DataFrame(matrix, index=["No-dementia", "Dementia"], columns=["No-dementia", "Dementia"])
        import matplotlib.pyplot as plt
        import seaborn as sns

        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False, linewidths=1, linecolor="white", ax=ax, annot_kws={"size": 14, "weight": "bold"})
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(f"{pretty_model(selected_model)} · pooled cross-validation counts")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        tn, fp = matrix[0]
        fn, tp = matrix[1]
        a, b, c, d = st.columns(4)
        a.metric("True Negative (TN)", tn)
        b.metric("False Positive (FP)", fp)
        c.metric("False Negative (FN)", fn)
        d.metric("True Positive (TP)", tp)
        st.markdown('<div class="nw-small"><b>TN:</b> correctly identified no-dementia. &nbsp; <b>FP:</b> no-dementia incorrectly flagged. &nbsp; <b>FN:</b> dementia-pattern recordings missed. &nbsp; <b>TP:</b> correctly identified dementia-pattern.</div>', unsafe_allow_html=True)

    with st.expander("View fold-by-fold results"):
        for model in models:
            st.markdown(f"**{pretty_model(model)}**")
            folds = results[model].get("fold_metrics", [])
            if folds:
                fold_rows = []
                for fold in folds:
                    fold_rows.append({
                        "Fold": fold.get("fold"),
                        "Samples": fold.get("n_samples"),
                        "Positive": fold.get("n_positive"),
                        "Negative": fold.get("n_negative"),
                        "Accuracy": fold.get("accuracy"),
                        "Precision": fold.get("precision"),
                        "Recall / Sensitivity": fold.get("recall_sensitivity"),
                        "Specificity": fold.get("specificity"),
                        "F1": fold.get("f1"),
                        "ROC-AUC": fold.get("roc_auc"),
                        "PR-AUC": fold.get("pr_auc"),
                    })
                st.dataframe(pd.DataFrame(fold_rows), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Human-readable screening report + PDF/DOCX/TXT exports
# -----------------------------------------------------------------------------
def _build_report(result) -> tuple[str, dict[str, Any]]:
    uploaded_name = st.session_state.get("uploaded_name", "Unknown recording")
    probability = float(safe_get(result, "probability_dementia_pattern", 0.0) or 0.0)
    probability = max(0.0, min(1.0, probability))
    model = pretty_model(safe_get(result, "model_name", "Unknown"))
    transcript = str(safe_get(result, "transcript", "") or "").strip()
    groups = safe_get(result, "feature_groups_used", {}) or {}
    contributions = safe_get(result, "top_contributing_features", {}) or {}

    shap_rows = []
    for feature, raw in contributions.items():
        value = float(raw)
        friendly, meaning = friendly_feature(str(feature))
        shap_rows.append({
            "feature": friendly,
            "raw_feature": str(feature),
            "shap_value": value,
            "absolute_impact": abs(value),
            "direction": "Toward dementia-pattern" if value > 0 else "Toward no-dementia-pattern",
            "meaning": meaning,
        })
    shap_rows.sort(key=lambda x: x["absolute_impact"], reverse=True)

    report = {
        "project": "NeuroWatch AI",
        "report_type": "Research Screening Report",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "recording": uploaded_name,
        "model": model,
        "classification": format_classification(result),
        "probability_dementia_pattern": probability,
        "probability_no_dementia_pattern": 1.0 - probability,
        "feature_groups_used": groups,
        "transcript": transcript,
        "top_contributing_features": shap_rows,
        "disclaimer": get_disclaimer(),
    }

    lines = [
        "NEUROWATCH AI — RESEARCH SCREENING REPORT",
        "=" * 72,
        "",
        "SESSION DETAILS",
        "-" * 72,
        f"Generated: {report['generated_at']}",
        f"Recording: {report['recording']}",
        f"Model used: {report['model']}",
        "",
        "1. SCREENING OUTPUT",
        "-" * 72,
        f"Classification: {report['classification']}",
        f"Dementia-pattern model output: {probability * 100:.2f}%",
        f"No-dementia-pattern model output: {(1.0 - probability) * 100:.2f}%",
        "",
        "2. SPEECH FEATURE GROUPS",
        "-" * 72,
    ]
    for label, key in [("Acoustic", "acoustic"), ("Temporal / Prosodic", "temporal"), ("Linguistic", "linguistic"), ("Semantic", "semantic")]:
        lines.append(f"{label}: {'Used' if groups.get(key, False) else 'Not used'}")
    lines += ["", "3. EXPLAINABILITY", "-" * 72, "Positive SHAP values push toward the dementia-pattern class; negative values push toward the no-dementia-pattern class."]
    for item in shap_rows:
        lines.append(f"{item['feature']}: {item['shap_value']:+.4f} — {item['direction']}")
    if not shap_rows:
        lines.append("SHAP explanation unavailable.")
    lines += ["", "4. GENERATED TRANSCRIPT", "-" * 72, transcript or "No transcript available.", "", "RESEARCH-USE DISCLAIMER", "-" * 72, report["disclaimer"], "NeuroWatch AI is an experimental research prototype; output should not be used to diagnose, treat, or make medical decisions."]
    return "\n".join(lines), report


def _report_html(report: dict[str, Any]) -> str:
    groups = report["feature_groups_used"]
    group_rows = "".join(
        f"<tr><td>{html.escape(label)}</td><td>{'Used' if groups.get(key, False) else 'Not used'}</td></tr>"
        for label, key in [("Acoustic", "acoustic"), ("Temporal / Prosodic", "temporal"), ("Linguistic", "linguistic"), ("Semantic", "semantic")]
    )
    shap_rows = "".join(
        f"<tr><td>{html.escape(x['feature'])}</td><td>{x['shap_value']:+.4f}</td><td>{html.escape(x['direction'])}</td><td>{html.escape(x['meaning'])}</td></tr>"
        for x in report["top_contributing_features"]
    ) or '<tr><td colspan="4">SHAP explanation unavailable.</td></tr>'
    transcript = html.escape(report["transcript"] or "No transcript available.").replace("\n", "<br>")
    return (
        '<div class="nw-report">'
        '<div class="nw-report-title">NeuroWatch AI</div>'
        '<div class="nw-report-sub">Research Screening Report • Explainable Speech-Based Cognitive Decline Screening</div>'
        f'<table class="nw-report-table"><tr><td><b>Generated</b></td><td>{html.escape(report["generated_at"])}</td></tr>'
        f'<tr><td><b>Recording</b></td><td>{html.escape(report["recording"])}</td></tr>'
        f'<tr><td><b>Model used</b></td><td>{html.escape(report["model"])}</td></tr></table>'
        '<div class="nw-report-section"><h4>1. Screening Output</h4>'
        '<table class="nw-report-table"><tr><th>Classification</th><th>Dementia-pattern output</th><th>No-dementia-pattern output</th></tr>'
        f'<tr><td><b>{html.escape(report["classification"])}</b></td><td>{report["probability_dementia_pattern"] * 100:.2f}%</td><td>{report["probability_no_dementia_pattern"] * 100:.2f}%</td></tr></table>'
        '<p class="nw-small">These are model classification outputs, not clinical probabilities or a diagnosis.</p></div>'
        '<div class="nw-report-section"><h4>2. Speech Feature Groups</h4>'
        f'<table class="nw-report-table"><tr><th>Feature group</th><th>Status</th></tr>{group_rows}</table></div>'
        '<div class="nw-report-section"><h4>3. Explainability</h4>'
        '<p class="nw-small">SHAP values describe how measured features influenced this individual model prediction.</p>'
        f'<table class="nw-report-table"><tr><th>Feature</th><th>SHAP</th><th>Direction</th><th>What it represents</th></tr>{shap_rows}</table></div>'
        '<div class="nw-report-section"><h4>4. Generated Transcript</h4>'
        f'<div class="nw-transcript">{transcript}</div></div>'
        f'<div class="nw-report-foot"><b>Research-use disclaimer:</b> {html.escape(report["disclaimer"])}<br><br>'
        'NeuroWatch AI is an experimental research prototype. Its output should not be used to diagnose, treat, or make medical decisions.</div>'
        '</div>'
    )


def _make_pdf(report: dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=16 * mm, leftMargin=16 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("NWTitle", parent=styles["Title"], fontSize=20, textColor=colors.HexColor("#10264d"), alignment=TA_CENTER, spaceAfter=5)
    sub = ParagraphStyle("NWSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#617594"), alignment=TA_CENTER, spaceAfter=14)
    heading = ParagraphStyle("NWHeading", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#183560"), spaceBefore=10, spaceAfter=7)
    body = ParagraphStyle("NWBody", parent=styles["BodyText"], fontSize=8.5, leading=12, textColor=colors.HexColor("#243b5d"))
    small = ParagraphStyle("NWSmall", parent=body, fontSize=7.5, textColor=colors.HexColor("#617594"))

    story = [Paragraph("NeuroWatch AI", title), Paragraph("Research Screening Report • Explainable Speech-Based Cognitive Decline Screening", sub)]
    meta = [["Generated", report["generated_at"]], ["Recording", report["recording"]], ["Model used", report["model"]]]
    t = Table(meta, colWidths=[35 * mm, 135 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#edf3f9")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#183560")),
        ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#d4dfeb")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [t, Spacer(1, 7)]

    story += [Paragraph("1. Screening Output", heading)]
    out = [["Classification", "Dementia-pattern output", "No-dementia-pattern output"], [report["classification"], f"{report['probability_dementia_pattern'] * 100:.2f}%", f"{report['probability_no_dementia_pattern'] * 100:.2f}%"]]
    t = Table(out, colWidths=[65 * mm, 52 * mm, 53 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf3f9")), ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#d4dfeb")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#243b5d")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [t, Paragraph("These are model classification outputs, not clinical probabilities or a diagnosis.", small)]

    story += [Paragraph("2. Speech Feature Groups", heading)]
    group_data = [["Feature group", "Status"]] + [[label, "Used" if report["feature_groups_used"].get(key, False) else "Not used"] for label, key in [("Acoustic", "acoustic"), ("Temporal / Prosodic", "temporal"), ("Linguistic", "linguistic"), ("Semantic", "semantic")]]
    t = Table(group_data, colWidths=[95 * mm, 75 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf3f9")), ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#d4dfeb")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#243b5d")), ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [t]

    story += [Paragraph("3. Explainability", heading), Paragraph("Positive SHAP values push the model toward the dementia-pattern class; negative values push it toward the no-dementia-pattern class.", small)]
    shap_data = [["Feature", "SHAP", "Direction", "What it represents"]]
    for x in report["top_contributing_features"]:
        shap_data.append([x["feature"], f"{x['shap_value']:+.4f}", x["direction"], x["meaning"]])
    if len(shap_data) == 1:
        shap_data.append(["No SHAP explanation available.", "", "", ""])
    shap_data = [[Paragraph(html.escape(str(c)), small if r else body) for c in row] for r, row in enumerate(shap_data)]
    t = Table(shap_data, colWidths=[35 * mm, 18 * mm, 38 * mm, 79 * mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf3f9")), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#d4dfeb")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [t]

    story += [Paragraph("4. Generated Transcript", heading), Paragraph(html.escape(report["transcript"] or "No transcript available.").replace("\n", "<br/>"), body), Spacer(1, 8)]
    story += [Paragraph("Research-use disclaimer: " + html.escape(report["disclaimer"]) + " NeuroWatch AI is an experimental research prototype. Its output should not be used to diagnose, treat, or make medical decisions.", small)]
    doc.build(story)
    return buffer.getvalue()


def _make_docx(report: dict[str, Any]) -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.65); section.bottom_margin = Inches(.65); section.left_margin = Inches(.7); section.right_margin = Inches(.7)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("NeuroWatch AI"); r.bold = True; r.font.size = Pt(22); r.font.color.rgb = RGBColor(16, 38, 77)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run("Research Screening Report • Explainable Speech-Based Cognitive Decline Screening").italic = True

    table = doc.add_table(rows=3, cols=2); table.style = "Table Grid"
    for i, (a, b) in enumerate([("Generated", report["generated_at"]), ("Recording", report["recording"]), ("Model used", report["model"])]):
        table.cell(i, 0).text = a; table.cell(i, 1).text = str(b)

    doc.add_heading("1. Screening Output", level=1)
    t = doc.add_table(rows=2, cols=3); t.style = "Table Grid"
    headers = ["Classification", "Dementia-pattern output", "No-dementia-pattern output"]
    vals = [report["classification"], f"{report['probability_dementia_pattern'] * 100:.2f}%", f"{report['probability_no_dementia_pattern'] * 100:.2f}%"]
    for i in range(3): t.cell(0, i).text = headers[i]; t.cell(1, i).text = vals[i]
    doc.add_paragraph("These are model classification outputs, not clinical probabilities or a diagnosis.")

    doc.add_heading("2. Speech Feature Groups", level=1)
    t = doc.add_table(rows=1, cols=2); t.style = "Table Grid"
    t.rows[0].cells[0].text = "Feature group"; t.rows[0].cells[1].text = "Status"
    for label, key in [("Acoustic", "acoustic"), ("Temporal / Prosodic", "temporal"), ("Linguistic", "linguistic"), ("Semantic", "semantic")]:
        row = t.add_row().cells; row[0].text = label; row[1].text = "Used" if report["feature_groups_used"].get(key, False) else "Not used"

    doc.add_heading("3. Explainability", level=1)
    doc.add_paragraph("Positive SHAP values push the model toward the dementia-pattern class; negative values push it toward the no-dementia-pattern class.")
    t = doc.add_table(rows=1, cols=4); t.style = "Table Grid"
    for i, text in enumerate(["Feature", "SHAP value", "Direction", "What it represents"]): t.rows[0].cells[i].text = text
    for x in report["top_contributing_features"]:
        row = t.add_row().cells; row[0].text = x["feature"]; row[1].text = f"{x['shap_value']:+.4f}"; row[2].text = x["direction"]; row[3].text = x["meaning"]
    if not report["top_contributing_features"]: doc.add_paragraph("SHAP explanation unavailable.")

    doc.add_heading("4. Generated Transcript", level=1)
    doc.add_paragraph(report["transcript"] or "No transcript available.")
    p = doc.add_paragraph(); r = p.add_run("Research-use disclaimer: " + report["disclaimer"] + " NeuroWatch AI is an experimental research prototype. Its output should not be used to diagnose, treat, or make medical decisions."); r.bold = True
    out = io.BytesIO(); doc.save(out); return out.getvalue()


def show_report() -> None:
    show_page_intro("Research Output", "Screening Report", "Review a clear, shareable summary of the current screening session.")
    result = st.session_state.get("prediction_result")
    if result is None:
        st.markdown('<div class="nw-info">Run an audio screening first. Your report will appear here after analysis.</div>', unsafe_allow_html=True)
        return

    report_text, report = _build_report(result)
    st.markdown(_report_html(report), unsafe_allow_html=True)

    st.markdown('<div class="nw-section"><h3>Download your report</h3></div>', unsafe_allow_html=True)
    st.markdown('<div class="nw-small">PDF is recommended for presentation or sharing. DOCX can be edited. TXT is useful for plain-text records.</div>', unsafe_allow_html=True)

    try:
        pdf_bytes = _make_pdf(report)
        pdf_error = None
    except Exception as exc:
        pdf_bytes = None; pdf_error = str(exc)
    try:
        docx_bytes = _make_docx(report)
        docx_error = None
    except Exception as exc:
        docx_bytes = None; docx_error = str(exc)

    if pdf_error:
        st.markdown(f'<div class="nw-alert"><b>PDF export unavailable:</b> {html.escape(pdf_error)}<br>Install <code>reportlab</code> in the project environment.</div>', unsafe_allow_html=True)
    if docx_error:
        st.markdown(f'<div class="nw-alert"><b>DOCX export unavailable:</b> {html.escape(docx_error)}<br>Install <code>python-docx</code> in the project environment.</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("⬇ Download PDF", data=pdf_bytes or b"", file_name="neurowatch_screening_report.pdf", mime="application/pdf", use_container_width=True, disabled=pdf_bytes is None)
    with c2:
        st.download_button("⬇ Download DOCX", data=docx_bytes or b"", file_name="neurowatch_screening_report.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True, disabled=docx_bytes is None)
    with c3:
        st.download_button("⬇ Download TXT", data=report_text, file_name="neurowatch_screening_report.txt", mime="text/plain", use_container_width=True)


# -----------------------------------------------------------------------------
# System status / About
# -----------------------------------------------------------------------------
def show_system_status() -> None:
    show_page_intro("System", "System Status", "Check whether the model and evaluation artifacts required by the prototype are available.")
    required_files = {
        "XGBoost model": MODELS_DIR / "xgboost_final.joblib",
        "LightGBM model": MODELS_DIR / "lightgbm_final.joblib",
        "Logistic Regression model": MODELS_DIR / "logistic_regression_final.joblib",
        "Preprocessing pipeline": MODELS_DIR / "preprocessing_pipeline.joblib",
        "Feature schema": MODELS_DIR / "feature_names.json",
        "Stage 5 CV results": RESULTS_PATH,
    }
    rows = [{"Component": name, "Status": "Available" if path.exists() else "Missing", "Location": str(path.relative_to(PROJECT_ROOT))} for name, path in required_files.items()]
    available = sum(x["Status"] == "Available" for x in rows)
    st.markdown(f'<div class="nw-success"><b>{available}/{len(rows)} required project artifacts are available.</b><br>This page reports file availability; it does not validate clinical performance.</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def show_about() -> None:
    show_page_intro("About", "About NeuroWatch AI", "A research prototype for explainable speech-based cognitive decline screening.")
    cols = st.columns(3)
    cards = [
        ("🎯", "Purpose", "Explore whether measurable speech characteristics can be used by machine-learning models to identify patterns associated with cognitive decline."),
        ("🔬", "Research workflow", "Speech is processed into available acoustic, temporal, linguistic and semantic features before model inference and SHAP explanation."),
        ("📄", "Research reporting", "The prototype presents screening output, transcript, feature explanations and a human-readable downloadable report."),
    ]
    for col, (icon, title, text) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="nw-card"><div class="nw-icon">{icon}</div><h3>{title}</h3><p>{text}</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="nw-section"><h3>Important note</h3></div>', unsafe_allow_html=True)
    show_disclaimer()


# -----------------------------------------------------------------------------
# Navigation
# -----------------------------------------------------------------------------
PAGES = [
    "Home",
    "Audio Screening",
    "Prediction",
    "Transcript",
    "Explainability",
    "Model Performance",
    "Screening Report",
    "System Status",
    "About",
]
PAGE_ICONS = {
    "Home": "⌂",
    "Audio Screening": "◉",
    "Prediction": "▥",
    "Transcript": "▤",
    "Explainability": "◈",
    "Model Performance": "⌁",
    "Screening Report": "▧",
    "System Status": "⚙",
    "About": "ⓘ",
}


def sidebar_navigation() -> str:
    # Navigation requests are applied BEFORE the radio widget is created.
    # This is the important Streamlit detail that prevents
    # StreamlitWidgetAlreadyInstantiatedError while still allowing Home
    # buttons to navigate to another page.
    requested = st.session_state.pop("requested_page", None)
    if "page" not in st.session_state or st.session_state.get("page") not in PAGES:
        st.session_state["page"] = "Home"
    if requested in PAGES:
        st.session_state["page"] = requested

    with st.sidebar:
        st.markdown('<div class="nw-sidebar-brand"><div class="nw-sidebar-logo">🧠</div><h2>NeuroWatch AI</h2><p>Speech for a brighter tomorrow</p></div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            PAGES,
            key="page",
            format_func=lambda p: f"{PAGE_ICONS[p]}   {p}",
            label_visibility="visible",
        )
        st.markdown('<div class="nw-sidebar-footer"><div style="font-size:1.7rem;">🍃</div><b>Research Prototype Only</b><br><span style="font-size:.76rem;color:#c7d8e9;">Not a medical diagnosis.</span></div>', unsafe_allow_html=True)
    return page


def main() -> None:
    page = sidebar_navigation()
    if page == "Home":
        show_home()
    elif page == "Audio Screening":
        show_audio_screening()
    elif page == "Prediction":
        result = st.session_state.get("prediction_result")
        show_page_intro("Screening Result", "Prediction", "View the model output from the latest analyzed recording.") if result is None else show_prediction(result)
        if result is None:
            st.markdown('<div class="nw-info">No prediction is available yet. Start a screening first.</div>', unsafe_allow_html=True)
    elif page == "Transcript":
        show_transcript()
    elif page == "Explainability":
        show_explainability()
    elif page == "Model Performance":
        show_model_performance()
    elif page == "Screening Report":
        show_report()
    elif page == "System Status":
        show_system_status()
    elif page == "About":
        show_about()


if __name__ == "__main__":
    main()



