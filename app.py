"""Aplikasi web Streamlit: Sistem Prediksi Produksi & Pengurangan Sisa Makanan McDonald's.

Dua peran pengguna:
- Staf Dapur   : mencatat penjualan & sisa makanan per shift dan melihat riwayat.
- Manajer Gerai: dasbor KPI, simulasi prediksi produksi AI, kelola menu (CRUD),
                 dan evaluasi model AI.

Jalankan dari terminal:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from db.database import get_connection, init_db, verify_password
from db.seed_data import NAMA_HARI, seed_all
from ml.predictor import (
    CUACA_VALID,
    HARI_VALID,
    NAMA_MENU_VALID,
    SHIFT_VALID,
    ModelGagalDimuatError,
    prediksi_produksi,
)

# ---------------------------------------------------------------------------
# Konstanta & lokasi berkas
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "ml" / "metrics.json"

# Warna grafik disamakan dengan token :root pada CSS di bawah
WARNA = {
    "merah": "#DA291C",
    "merah_teks": "#A61E13",
    "kuning": "#FFC72C",
    "abu": "#374151",
    "tinta": "#111827",
    "tinta_2": "#4B5563",
    "tinta_3": "#6B7280",
    "garis": "#E5E7EB",
    "kertas": "#F8F9FA",
    "permukaan": "#FFFFFF",
}

NAV_MANAJER = (
    ("dasbor", "Dasbor"),
    ("prediksi", "Prediksi Produksi AI"),
    ("menu", "Kelola Menu"),
    ("evaluasi", "Evaluasi Model AI"),
)

NAV_STAF = (
    ("catat", "Catat Penjualan"),
    ("riwayat", "Riwayat & Koreksi"),
)

JUDUL_MANAJER = {
    "dasbor": (
        "Dasbor Produksi Gerai",
        "Pantau sisa makanan dan kerugian, hitung target masak dengan AI, kelola daftar menu, serta tinjau akurasi model.",
    ),
    "prediksi": (
        "Prediksi Produksi AI",
        "Simulasikan permintaan penjualan per shift untuk mendapatkan target masak optimal dan saran tindakan.",
    ),
    "menu": (
        "Kelola Menu",
        "Atur daftar menu, biaya bahan per porsi, dan harga jual yang dipakai untuk menghitung estimasi kerugian.",
    ),
    "evaluasi": (
        "Evaluasi Model AI",
        "Tinjau akurasi model RandomForestRegressor berdasarkan data uji yang tidak dipakai saat pelatihan.",
    ),
}
KELAS_RISIKO = {"Rendah": "rendah", "Sedang": "sedang", "Tinggi": "tinggi"}
LABEL_PERAN = {"staf": "Staf Dapur", "manajer": "Manajer Gerai"}

# ---------------------------------------------------------------------------
# Token desain & gaya antarmuka (tema bersih putih/abu dengan aksen merah-kuning)
# ---------------------------------------------------------------------------
CSS = """
:root {
  /* TIPE — rasio 1.25 (major third) */
  --font-display: "Futura", "Avenir Next Condensed", "Trebuchet MS", sans-serif;
  --font-text: "Avenir Next", "Segoe UI", "Helvetica Neue", sans-serif;
  --step--1: 0.8rem; --step-0: 1rem; --step-1: 1.25rem; --step-2: 1.5625rem;
  --step-3: 1.9531rem; --step-4: 2.4414rem; --step-5: 3.0518rem; --step-6: 3.8147rem;

  /* RUANG — basis 4px */
  --space-3xs: 0.25rem; --space-2xs: 0.5rem; --space-xs: 0.75rem; --space-s: 1rem;
  --space-m: 1.5rem; --space-l: 2rem; --space-xl: 3rem; --space-2xl: 4rem;

  /* WARNA — netral sejuk + merah McDonald's, kuning emas sebagai sorotan */
  --kertas: #F8F9FA; --permukaan: #FFFFFF; --garis: #E5E7EB; --garis-kuat: #D1D5DB;
  --tinta: #111827; --tinta-2: #4B5563; --tinta-3: #6B7280;
  --merah: #DA291C; --merah-hover: #B82016; --merah-teks: #A61E13;
  --merah-muda: #FDEEEB; --kuning: #FFC72C; --kuning-hover: #EDB71C; --kuning-muda: #FFF8E1;
  --hijau: #166534; --hijau-muda: #E7F3EB; --hijau-garis: #B7DCC4;
  --merah-garis: #F0C4BE;
  --amber-teks: #7A4A00; --amber-muda: #FFF3D1; --amber-garis: #E8D49B;
  --kuning-garis: #F3E4B5;
  --abu-grafik: #374151;
  --cincin: rgba(218, 41, 28, 0.16);
  --putih-garis: rgba(255, 255, 255, 0.28);

  /* BENTUK — satu radius, dua bayangan halus */
  --radius: 14px;
  --shadow-1: 0 1px 2px rgba(17, 24, 39, 0.04), 0 1px 3px rgba(17, 24, 39, 0.06);
  --shadow-2: 0 4px 6px rgba(17, 24, 39, 0.04), 0 12px 28px rgba(17, 24, 39, 0.08);

  /* GERAK — tiga durasi, dua easing */
  --dur-fast: 120ms; --dur: 200ms; --dur-slow: 360ms;
  --ease: cubic-bezier(0.2, 0, 0, 1); --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
}

html, body { background: var(--kertas); }
.stApp { background: var(--kertas); color: var(--tinta); font-family: var(--font-text) !important; }
.stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-baseweb="select"] *, .stApp [data-testid="stMarkdownContainer"] {
  font-family: var(--font-text) !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp .font-display { font-family: var(--font-display) !important; }
.stApp [data-testid="stIconMaterial"], .stApp .material-symbols-rounded { font-family: "Material Symbols Rounded" !important; }
[data-testid="stHeaderActionElements"] { display: none !important; }
[data-testid="stHeader"] { display: block !important; background: transparent !important; height: 0 !important; pointer-events: none; }
[data-testid="stToolbar"] { display: flex !important; background: transparent !important; padding: 0 !important; pointer-events: auto; }
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], footer { display: none !important; }
/* Tombol buka sidebar saat sidebar diciutkan (terutama di ponsel) tetap tampil dan mudah disentuh */
[data-testid="stExpandSidebarButton"] {
  display: inline-flex !important; align-items: center; justify-content: center; gap: var(--space-3xs);
  width: auto !important; min-width: 44px !important; height: 40px !important;
  margin: var(--space-2xs) 0 0 var(--space-xs); padding: 0 var(--space-s) !important;
  border: 1px solid var(--garis) !important; border-radius: var(--radius) !important;
  background: var(--permukaan) !important; color: var(--tinta) !important;
  box-shadow: var(--shadow-1) !important; cursor: pointer;
}
[data-testid="stExpandSidebarButton"]::after { content: "Menu"; font-family: var(--font-text); font-size: var(--step--1); font-weight: 700; color: var(--tinta); }
[data-testid="stExpandSidebarButton"] span { color: var(--tinta) !important; }
[data-testid="stExpandSidebarButton"]:hover { border-color: var(--garis-kuat) !important; background: var(--kertas) !important; }
[data-testid="stExpandSidebarButton"]:focus-visible { outline: 3px solid var(--tinta) !important; outline-offset: 2px; }
.block-container { max-width: 1240px; padding: var(--space-xl) var(--space-xl) var(--space-2xl); }

/* ---------- Tipografi & elemen HTML kustom ---------- */
h1, h2, h3, h4 { font-family: var(--font-display) !important; font-weight: 700 !important; color: var(--tinta); letter-spacing: -0.01em; }
.stMarkdown p { color: var(--tinta-2); line-height: 1.6; }
.stMarkdown .eyebrow, p.eyebrow {
  margin: 0 0 var(--space-2xs) 0 !important; font-family: var(--font-text) !important;
  font-size: var(--step--1) !important; font-weight: 700 !important; letter-spacing: 0.12em;
  text-transform: uppercase; color: var(--merah-teks) !important;
}
.stMarkdown .page-title { margin: 0 0 var(--space-2xs) 0 !important; font-size: var(--step-4) !important; line-height: 1.08 !important; color: var(--tinta) !important; }
.stMarkdown .page-desc { margin: 0 !important; max-width: 68ch; font-size: var(--step-0) !important; color: var(--tinta-2) !important; line-height: 1.6 !important; }
.stMarkdown .section-title { margin: 0 !important; font-size: var(--step-2) !important; line-height: 1.15 !important; }
.stMarkdown .section-desc { margin: var(--space-3xs) 0 0 0 !important; font-size: var(--step-0) !important; color: var(--tinta-2) !important; }
.stMarkdown .card-title { margin: 0 !important; font-size: var(--step-1) !important; line-height: 1.2 !important; }
.stMarkdown .card-desc { margin: var(--space-2xs) 0 0 0 !important; font-size: var(--step-0) !important; color: var(--tinta-2) !important; line-height: 1.55 !important; }
.section-head { margin: var(--space-xl) 0 var(--space-s) 0; }
.section-head.rapat-atas { margin-top: 0; }
.spacer-field { height: var(--space-l); }
.rule { height: 1px; background: var(--garis); margin: var(--space-s) 0 var(--space-m); }
.page-head { margin: 0 0 var(--space-l) 0; }

/* ---------- Sidebar operasional ---------- */
[data-testid="stSidebar"] {
  background: var(--permukaan) !important; border-right: 1px solid var(--garis);
  width: 280px !important;
}
[data-testid="stSidebar"] > div:first-child { background: var(--permukaan); }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 0; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: var(--space-m) var(--space-m) var(--space-l); }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button { color: var(--tinta-2); }
.sidebar-brand { display: flex; align-items: center; gap: var(--space-xs); }
.sidebar-brand-name { display: block; font-family: var(--font-display) !important; font-weight: 700; font-size: var(--step-1); color: var(--tinta); line-height: 1.1; }
.sidebar-brand-sub { display: block; margin-top: var(--space-3xs); font-size: var(--step--1); color: var(--tinta-2); }
.sidebar-rule { height: 1px; background: var(--garis); margin: var(--space-m) 0; }
.stMarkdown .sidebar-label { margin: 0 0 var(--space-2xs) 0 !important; font-size: var(--step--1) !important; font-weight: 700 !important; letter-spacing: 0.1em; text-transform: uppercase; color: var(--tinta-3) !important; }
.stMarkdown .sidebar-nama { margin: 0 0 var(--space-2xs) 0 !important; font-family: var(--font-display) !important; font-weight: 700 !important; font-size: var(--step-1) !important; line-height: 1.15 !important; color: var(--tinta) !important; }
.stMarkdown .sidebar-email { margin: var(--space-2xs) 0 0 0 !important; font-size: var(--step--1) !important; color: var(--tinta-2) !important; overflow-wrap: anywhere; }
.role-badge {
  display: inline-flex; align-items: center; gap: var(--space-2xs);
  padding: var(--space-3xs) var(--space-xs); border-radius: var(--radius);
  font-family: var(--font-text) !important; font-size: var(--step--1) !important;
  font-weight: 700 !important; line-height: 1.3; white-space: nowrap;
}
.role-badge::before { content: ""; width: 7px; height: 7px; border-radius: var(--radius); background: currentColor; display: inline-block; }
.role-badge.manajer { background: var(--merah-muda); color: var(--merah-teks); }
.role-badge.staf { background: var(--kuning-muda); color: var(--amber-teks); }
.st-key-sidebar_nav [data-testid="stVerticalBlock"] { gap: var(--space-2xs) !important; }
[data-testid="stSidebar"] .stButton { margin: 0; }
[data-testid="stSidebar"] .stButton > button {
  justify-content: flex-start; text-align: left; min-height: 44px;
  background: transparent !important; border: 1px solid transparent !important;
  color: var(--tinta-2) !important; font-weight: 600 !important;
  padding: var(--space-2xs) var(--space-s) !important; border-radius: var(--radius) !important;
  box-shadow: none !important;
}
[data-testid="stSidebar"] .stButton > button p { text-align: left; font-weight: 600 !important; }
[data-testid="stSidebar"] .stButton > button [data-testid="stMarkdownContainer"] { flex: 1; text-align: left; }
[data-testid="stSidebar"] .stButton > button:hover {
  background: var(--kertas) !important; color: var(--tinta) !important; border-color: var(--garis) !important;
}
[data-testid="stSidebar"] .stButton > button:active { transform: translateY(1px); }
[data-testid="stSidebar"] .stButton > button:focus-visible { outline: 3px solid var(--tinta) !important; outline-offset: 2px !important; }
[data-testid="stSidebar"] [class*="st-key-nav_aktif_"] button {
  background: var(--merah-muda) !important; color: var(--merah-teks) !important;
  border-color: transparent !important; box-shadow: inset 3px 0 0 var(--merah) !important;
}
[data-testid="stSidebar"] [class*="st-key-nav_aktif_"] button:hover {
  background: var(--merah-muda) !important; color: var(--merah-teks) !important; border-color: transparent !important;
}
.st-key-sidebar_keluar { margin-top: var(--space-s); }
[data-testid="stSidebar"] .st-key-tombol_keluar button {
  justify-content: center; text-align: center; background: var(--permukaan) !important;
  border: 1px solid var(--garis) !important; color: var(--tinta) !important;
}
[data-testid="stSidebar"] .st-key-tombol_keluar button:hover {
  background: var(--merah-muda) !important; border-color: var(--merah) !important; color: var(--merah-teks) !important;
}
[data-testid="stSidebar"] .st-key-tombol_keluar button p { text-align: center; }

/* ---------- Kartu (st.container border=True dengan key "kartu_...") ---------- */
[class*="st-key-kartu_"] {
  background: var(--permukaan) !important; border: 1px solid var(--garis) !important;
  border-radius: var(--radius) !important; padding: var(--space-m) !important;
  box-shadow: var(--shadow-1); gap: var(--space-s) !important;
}
[class*="st-key-kartu_"] [data-testid="stHorizontalBlock"] { gap: var(--space-s) !important; }
[class*="st-key-kartu_"] [data-testid="stForm"] { margin-top: var(--space-2xs); }

/* ---------- Tombol: semua state ---------- */
.stButton > button, .stFormSubmitButton > button, [data-testid="stDownloadButton"] > button {
  min-height: 44px; width: 100%; border-radius: var(--radius) !important;
  border: 1px solid var(--garis) !important; background: var(--permukaan) !important;
  color: var(--tinta) !important; font-family: var(--font-text) !important;
  font-size: var(--step-0) !important; font-weight: 600 !important;
  padding: var(--space-2xs) var(--space-s) !important; box-shadow: none !important;
  transition: background-color var(--dur-fast) var(--ease), color var(--dur-fast) var(--ease),
              border-color var(--dur-fast) var(--ease), transform var(--dur-fast) var(--ease),
              box-shadow var(--dur-fast) var(--ease);
}
.stButton > button:hover, .stFormSubmitButton > button:hover { border-color: var(--garis-kuat) !important; background: var(--kertas) !important; }
.stButton > button:active, .stFormSubmitButton > button:active { transform: translateY(1px); }
.stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible { outline: 3px solid var(--tinta) !important; outline-offset: 2px !important; }
.stButton > button:disabled, .stFormSubmitButton > button:disabled { opacity: 0.45; cursor: not-allowed; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--merah) !important; border-color: var(--merah) !important; color: var(--permukaan) !important;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: var(--merah-hover) !important; border-color: var(--merah-hover) !important; color: var(--permukaan) !important;
}
.stButton > button[kind="primary"]:focus-visible, .stFormSubmitButton > button[kind="primary"]:focus-visible,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:focus-visible { outline-color: var(--tinta) !important; }
.stButton > button[kind="primary"]:active, .stFormSubmitButton > button[kind="primaryFormSubmit"]:active,
[data-testid="stBaseButton-primaryFormSubmit"]:active { background: var(--merah-hover) !important; }

/* Tombol hapus data (berdasarkan key widget) */
.st-key-tombol_hapus_log button, .st-key-hapus_menu_btn button {
  background: var(--merah-muda) !important; border-color: var(--merah) !important; color: var(--merah-teks) !important;
}
.st-key-tombol_hapus_log button:hover, .st-key-hapus_menu_btn button:hover { background: var(--merah) !important; border-color: var(--merah) !important; color: var(--permukaan) !important; }

/* ---------- Input & label ---------- */
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div:first-child {
  border-radius: var(--radius) !important; border-color: var(--garis) !important; background-color: var(--permukaan) !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within, [data-baseweb="select"] > div:first-child:focus-within {
  border-color: var(--merah) !important; box-shadow: 0 0 0 3px var(--cincin) !important;
}
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input, [data-testid="stDateInput"] input {
  min-height: 44px; font-family: var(--font-text) !important; color: var(--tinta) !important;
}
[data-baseweb="select"] { font-family: var(--font-text) !important; }
[data-testid="stTextInput"] input::placeholder, [data-testid="stNumberInput"] input::placeholder,
[data-baseweb="input"] input::placeholder { color: var(--tinta-3) !important; opacity: 1 !important; }
[data-baseweb="select"] > div { min-height: 44px; }
/* Tombol naik/turun bawaan Streamlit tidak memiliki nama aksesibel dan terlalu kecil untuk sentuh;
   nilai tetap dapat diketik atau diubah dengan tombol panah pada papan ketik. */
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { display: none !important; }
[data-testid="stNumberInputContainer"] {
  border: none !important; background: transparent !important; border-radius: var(--radius) !important;
  height: auto !important; min-height: 44px !important; overflow: visible !important; align-items: center !important;
}
[data-testid="stNumberInputContainer"] [data-baseweb="input"] { border: 1px solid var(--garis) !important; }
/* Tombol tampilkan kata sandi bawaan Streamlit berlabel Inggris; disembunyikan agar seluruh teks antarmuka Bahasa Indonesia. */
[data-testid="stTextInputRootElement"] button[aria-label*="password" i] { display: none !important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label p, [data-testid="stWidgetLabel"] div {
  font-family: var(--font-text) !important; font-size: var(--step-0) !important;
  font-weight: 600 !important; color: var(--tinta) !important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  font-family: var(--font-text) !important; font-size: var(--step--1) !important;
  color: var(--tinta-3) !important; line-height: 1.5 !important;
}
/* Matikan redup bawaan Streamlit (opacity 0.6) agar teks keterangan tetap memenuhi kontras AA */
[data-testid="stCaptionContainer"] { opacity: 1 !important; }

/* ---------- Expander, alert, dataframe ---------- */
[data-testid="stExpander"] details { border: 1px solid var(--garis) !important; border-radius: var(--radius) !important; background: var(--permukaan); box-shadow: var(--shadow-1); overflow: hidden; }
[data-testid="stExpander"] summary { font-family: var(--font-text) !important; font-weight: 600; color: var(--tinta); padding: var(--space-s) var(--space-m) !important; min-height: 44px; }
[data-testid="stExpander"] summary:focus-visible { outline: 3px solid var(--tinta) !important; outline-offset: -3px; }
[data-testid="stAlert"] { border-radius: var(--radius) !important; border: none !important; background: transparent !important; font-family: var(--font-text); }
[data-testid="stAlert"] [data-testid="stAlertContainer"],
[data-testid="stAlert"] [data-testid="stAlertContainer"] div,
[data-testid="stAlert"] p { font-family: var(--font-text) !important; }
[data-testid="stAlert"] [data-testid="stAlertContainer"] { border-radius: var(--radius) !important; border: 1px solid var(--garis); padding: var(--space-xs) var(--space-s) !important; }
[data-testid="stAlert"] p { font-size: var(--step-0) !important; color: inherit !important; line-height: 1.55 !important; }
/* Warna status memakai token yang sudah lolos uji kontras (bukan hijau/merah bawaan Streamlit) */
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"] {
  background-color: var(--hijau-muda) !important; color: var(--hijau) !important; border-color: var(--hijau-garis) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"] {
  background-color: var(--merah-muda) !important; color: var(--merah-teks) !important; border-color: var(--merah-garis) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) [data-testid="stAlertContainer"] {
  background-color: var(--amber-muda) !important; color: var(--amber-teks) !important; border-color: var(--amber-garis) !important;
}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"] {
  background-color: var(--kertas) !important; color: var(--tinta) !important; border-color: var(--garis) !important;
}
[data-testid="stDataFrame"] { border: 1px solid var(--garis); border-radius: var(--radius); overflow: hidden; background: var(--permukaan); width: 100% !important; }

/* ---------- Merek ---------- */
.brand-mark {
  width: 44px; height: 44px; flex: 0 0 44px; border-radius: var(--radius); background: var(--merah);
  color: var(--kuning); font-family: var(--font-display) !important; font-weight: 700;
  font-size: var(--step-2); display: flex; align-items: center; justify-content: center; line-height: 1;
}

/* ---------- Halaman masuk ---------- */
.st-key-login_layout { max-width: 440px; margin: 0 auto; padding-top: clamp(var(--space-m), 5vh, var(--space-xl)); padding-bottom: var(--space-l); }
.st-key-login_card {
  background: var(--permukaan); border: 1px solid var(--garis); border-top: 4px solid var(--merah);
  border-radius: var(--radius); padding: var(--space-m); box-shadow: var(--shadow-2);
}
.st-key-login_card [data-testid="stVerticalBlock"] { gap: var(--space-2xs); }
.login-brand { display: flex; align-items: center; gap: var(--space-xs); margin-bottom: var(--space-s); }
.login-brand .brand-mark { width: 40px; height: 40px; flex: 0 0 40px; font-size: var(--step-1); }
.login-brand-text { font-size: var(--step--1); font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--tinta-2); }
.stMarkdown .login-judul { margin: 0 0 var(--space-2xs) 0 !important; font-size: var(--step-2) !important; line-height: 1.16 !important; letter-spacing: -0.01em; color: var(--tinta) !important; }
.stMarkdown .login-desc { margin: 0 !important; font-size: var(--step--1) !important; line-height: 1.6 !important; color: var(--tinta-2) !important; }
.login-rule { height: 1px; background: var(--garis); margin: var(--space-s) 0; }
.st-key-login_card .eyebrow { margin-bottom: 0 !important; }
.login-kartu-judul { margin: 0 !important; font-size: var(--step-2) !important; line-height: 1.15 !important; }
.st-key-login_card .card-desc { margin: 0 0 var(--space-2xs) 0 !important; font-size: var(--step--1) !important; }
.st-key-login_card [data-testid="stForm"] { padding: 0; border: none; }
.st-key-login_card [data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: var(--space-s); }
.st-key-login_card [data-testid="stFormSubmitButton"] { margin-top: var(--space-2xs); }
.login-divider { height: 1px; background: var(--garis); margin: var(--space-s) 0 var(--space-xs); }
.login-catatan { background: var(--kuning-muda); border: 1px solid var(--kuning-garis); border-radius: var(--radius); padding: var(--space-xs) var(--space-s); margin-top: var(--space-2xs); }
.login-catatan p { margin: 0 !important; font-size: var(--step--1) !important; color: var(--tinta-2) !important; line-height: 1.65; }
.login-catatan strong { color: var(--tinta); font-weight: 700; }

/* ---------- KPI ---------- */
.kpi-card {
  background: var(--permukaan); border: 1px solid var(--garis); border-radius: var(--radius);
  padding: var(--space-m); box-shadow: var(--shadow-1); height: 100%; min-height: 176px;
  display: flex; flex-direction: column;
}
.kpi-bar { width: 40px; height: 4px; border-radius: var(--radius); background: var(--merah); margin-bottom: var(--space-xs); }
.kpi-card.kuning .kpi-bar { background: var(--kuning); }
.stMarkdown .kpi-label { margin: 0 !important; font-size: var(--step--1) !important; font-weight: 700 !important; letter-spacing: 0.08em; text-transform: uppercase; color: var(--tinta-2) !important; }
.stMarkdown .kpi-value { margin: var(--space-2xs) 0 0 0 !important; font-family: var(--font-display) !important; font-weight: 700 !important; font-size: var(--step-4) !important; line-height: 1.02 !important; color: var(--tinta) !important; letter-spacing: -0.02em; }
.stMarkdown .kpi-value.kpi-teks { font-size: var(--step-2) !important; line-height: 1.15 !important; letter-spacing: -0.01em; }
.stMarkdown .kpi-unit { font-family: var(--font-text) !important; font-size: var(--step-0) !important; font-weight: 600 !important; color: var(--tinta-2) !important; margin-left: var(--space-3xs); letter-spacing: 0; }
.stMarkdown .kpi-sub { margin: auto 0 0 0 !important; padding-top: var(--space-s); font-size: var(--step--1) !important; color: var(--tinta-2) !important; line-height: 1.5 !important; }

/* ---------- Lencana risiko ---------- */
.risk-badge {
  display: inline-flex; align-items: center; gap: var(--space-2xs);
  padding: var(--space-3xs) var(--space-xs); border-radius: var(--radius);
  font-family: var(--font-text) !important; font-size: var(--step--1) !important;
  font-weight: 700 !important; line-height: 1.3; white-space: nowrap;
}
.risk-badge::before { content: ""; width: 8px; height: 8px; border-radius: var(--radius); background: currentColor; display: inline-block; }
.risk-badge.rendah { background: var(--hijau-muda); color: var(--hijau); }
.risk-badge.sedang { background: var(--amber-muda); color: var(--amber-teks); }
.risk-badge.tinggi { background: var(--merah-muda); color: var(--merah-teks); }

/* ---------- Tiket Target Masak AI ---------- */
.ticket {
  position: relative; background: var(--permukaan); border: 1px solid var(--garis);
  border-radius: var(--radius); box-shadow: var(--shadow-2); padding: var(--space-l);
  overflow: hidden; border-left: 6px solid var(--merah);
}
.ticket.rendah { border-left-color: var(--hijau); }
.ticket.sedang { border-left-color: var(--kuning); }
.ticket.tinggi { border-left-color: var(--merah); }
.ticket.kompak { padding: var(--space-m); }
.ticket-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-s); flex-wrap: wrap; }
.stMarkdown .ticket-eyebrow { margin: 0 !important; font-family: var(--font-text) !important; font-size: var(--step--1) !important; font-weight: 700 !important; letter-spacing: 0.14em; text-transform: uppercase; color: var(--tinta-2) !important; }
.stMarkdown .ticket-kondisi { margin: var(--space-2xs) 0 0 0 !important; font-size: var(--step--1) !important; color: var(--tinta-2) !important; }
.ticket-main { display: flex; align-items: flex-end; gap: var(--space-m); flex-wrap: wrap; margin-top: var(--space-s); }
.stMarkdown .ticket-label { margin: 0 0 var(--space-3xs) 0 !important; font-size: var(--step--1) !important; font-weight: 600 !important; color: var(--tinta-2) !important; }
.stMarkdown .ticket-angka { margin: 0 !important; font-family: var(--font-display) !important; font-weight: 700 !important; font-size: var(--step-6) !important; line-height: 0.9 !important; color: var(--tinta) !important; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.ticket.kompak .ticket-angka { font-size: var(--step-5) !important; }
.stMarkdown .ticket-satuan { font-family: var(--font-text) !important; font-size: var(--step-0) !important; font-weight: 600 !important; color: var(--tinta-2) !important; margin-left: var(--space-2xs); letter-spacing: 0; }
.ticket-fakta { display: flex; flex-wrap: wrap; gap: var(--space-s) var(--space-m); padding-bottom: var(--space-2xs); }
.stMarkdown .fakta-label { margin: 0 0 var(--space-3xs) 0 !important; font-size: var(--step--1) !important; color: var(--tinta-2) !important; }
.stMarkdown .fakta-nilai { margin: 0 !important; font-family: var(--font-display) !important; font-weight: 700 !important; font-size: var(--step-1) !important; line-height: 1.1 !important; color: var(--tinta) !important; font-variant-numeric: tabular-nums; }
.ticket-perforasi { position: relative; border-top: 2px dashed var(--garis); margin: var(--space-m) calc(-1 * var(--space-l)) var(--space-m); }
.ticket.kompak .ticket-perforasi { margin-left: calc(-1 * var(--space-m)); margin-right: calc(-1 * var(--space-m)); }
.ticket-perforasi::before, .ticket-perforasi::after { content: ""; position: absolute; top: -10px; width: 18px; height: 18px; border-radius: var(--radius); background: var(--kertas); }
.ticket-perforasi::before { left: -9px; }
.ticket-perforasi::after { right: -9px; }
.stMarkdown .ticket-peringatan { margin: 0 0 var(--space-s) 0 !important; padding: var(--space-2xs) var(--space-xs); border-radius: var(--radius); font-size: var(--step--1) !important; font-weight: 600 !important; line-height: 1.5 !important; }
.stMarkdown .ticket-peringatan.tinggi { background: var(--merah-muda); color: var(--merah-teks) !important; }
.stMarkdown .ticket-peringatan.sedang { background: var(--amber-muda); color: var(--amber-teks) !important; }
.stMarkdown .ticket-saran { margin: 0 !important; font-size: var(--step-0) !important; line-height: 1.6 !important; color: var(--tinta) !important; }
.stMarkdown .ticket-saran-label { display: block; margin-bottom: var(--space-3xs); font-size: var(--step--1) !important; font-weight: 700 !important; letter-spacing: 0.1em; text-transform: uppercase; color: var(--merah-teks) !important; }
.stMarkdown .ticket-catatan { margin: var(--space-s) 0 0 0 !important; font-size: var(--step--1) !important; color: var(--tinta-3) !important; line-height: 1.5; }

/* ---------- Form & kotak hitung otomatis ---------- */
.stMarkdown .form-note { margin: var(--space-2xs) 0 0 0 !important; font-size: var(--step--1) !important; color: var(--tinta-2) !important; line-height: 1.5; }
.stMarkdown .form-note strong { color: var(--tinta); }
.hitung-box {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-s);
  background: var(--kertas); border: 1px solid var(--garis); border-radius: var(--radius);
  padding: var(--space-s); margin-top: var(--space-2xs);
}
.hitung-box.tidak-valid { background: var(--merah-muda); border-color: var(--merah); }
.stMarkdown .hitung-label { margin: 0 0 var(--space-3xs) 0 !important; font-size: var(--step--1) !important; font-weight: 600 !important; color: var(--tinta-2) !important; }
.stMarkdown .hitung-nilai { margin: 0 !important; font-family: var(--font-display) !important; font-weight: 700 !important; font-size: var(--step-2) !important; line-height: 1.1 !important; color: var(--tinta) !important; font-variant-numeric: tabular-nums; }
.stMarkdown .hitung-nilai.kerugian { color: var(--merah-teks) !important; }
.hitung-nilai span { font-family: var(--font-text) !important; font-size: var(--step--1) !important; font-weight: 600 !important; color: var(--tinta-2) !important; margin-left: var(--space-3xs); }

/* ---------- Empty state ---------- */
.empty-state { background: var(--permukaan); border: 1px dashed var(--garis-kuat); border-radius: var(--radius); padding: var(--space-l); }
.stMarkdown .empty-state h3 { margin: 0 0 var(--space-2xs) 0 !important; font-size: var(--step-1) !important; }
.stMarkdown .empty-state p { margin: 0 !important; max-width: 64ch; color: var(--tinta-2) !important; }

/* ---------- Responsif (ponsel) ---------- */
@media (max-width: 760px) {
  .block-container { padding: calc(var(--space-xl) + var(--space-xs)) var(--space-s) var(--space-xl); }
  .stApp:has(.st-key-login_layout) .block-container { padding-top: var(--space-s); }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: var(--space-s) !important; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex: 1 1 100% !important; width: 100% !important; min-width: 0 !important; }
  .st-key-login_layout { padding-top: var(--space-m); padding-bottom: var(--space-l); }
  .st-key-login_card { padding: var(--space-m); }
  .stMarkdown .login-judul { font-size: var(--step-1) !important; }
  .stMarkdown .page-title { font-size: var(--step-3) !important; }
  .ticket { padding: var(--space-m); }
  .ticket-perforasi { margin-left: calc(-1 * var(--space-m)); margin-right: calc(-1 * var(--space-m)); }
  .kpi-card { min-height: auto; }
  .stMarkdown .kpi-value { font-size: var(--step-3) !important; }
  .stMarkdown .hitung-nilai { font-size: var(--step-1) !important; }
  .spacer-field { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; scroll-behavior: auto !important; }
}
"""


# ---------------------------------------------------------------------------
# Utilitas format & HTML
# ---------------------------------------------------------------------------
def e(nilai) -> str:
    """Meng-escape nilai dinamis sebelum disisipkan ke HTML kustom."""
    return escape(str(nilai))


def format_rupiah(nilai) -> str:
    """Memformat angka menjadi rupiah dengan pemisah ribuan titik, misal Rp 72.000."""
    return "Rp " + f"{int(round(float(nilai))):,}".replace(",", ".")


def format_desimal(nilai, digit: int = 1) -> str:
    """Memformat angka dengan koma desimal gaya Indonesia, misal 17,7."""
    teks = f"{float(nilai):,.{digit}f}"
    return teks.replace(",", "_").replace(".", ",").replace("_", ".")


def format_tanggal(teks_iso: str) -> str:
    """Mengubah tanggal ISO (YYYY-MM-DD) menjadi DD/MM/YYYY untuk tampilan."""
    try:
        return datetime.strptime(str(teks_iso), "%Y-%m-%d").strftime("%d/%m/%Y")
    except (TypeError, ValueError):
        return str(teks_iso)


def format_waktu(teks: str) -> str:
    """Mengubah cap waktu SQLite atau ISO menjadi DD/MM/YYYY HH:MM."""
    teks_bersih = str(teks).strip()
    for pola in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(teks_bersih, pola).strftime("%d/%m/%Y %H:%M")
        except (TypeError, ValueError):
            continue
    return teks_bersih


def html_kosong(judul: str, deskripsi: str) -> str:
    """Template empty state yang menjelaskan keadaan dan langkah berikutnya."""
    return f'<div class="empty-state"><h3>{e(judul)}</h3><p>{e(deskripsi)}</p></div>'


def html_kpi(label: str, nilai: str, sub: str, unit: str = "", kelas: str = "", teks: bool = False) -> str:
    """Template kartu KPI pada dasbor manajer."""
    kelas_nilai = "kpi-value kpi-teks" if teks else "kpi-value"
    unit_html = f'<span class="kpi-unit">{e(unit)}</span>' if unit else ""
    return (
        f'<div class="kpi-card {kelas}"><div class="kpi-bar"></div>'
        f'<p class="kpi-label">{e(label)}</p>'
        f'<p class="{kelas_nilai}">{nilai}{unit_html}</p>'
        f'<p class="kpi-sub">{e(sub)}</p></div>'
    )


def html_tiket(hasil: dict, kompak: bool = False) -> str:
    """Template 'Tiket Target Masak' untuk hasil prediksi AI."""
    risiko = hasil["tingkat_risiko_sisa"]
    kelas = KELAS_RISIKO.get(risiko, "sedang")
    promo_teks = "Ada promo" if hasil["ada_promo"] else "Tanpa promo"
    kondisi = (
        f"{hasil['nama_menu']} · {hasil['hari']} {hasil['shift']} · "
        f"{hasil['cuaca']} · {promo_teks}"
    )

    peringatan = ""
    if risiko == "Tinggi":
        peringatan = (
            '<p class="ticket-peringatan tinggi">Peringatan risiko sisa berlebih: '
            "permintaan diperkirakan jauh di bawah rata-rata menu.</p>"
        )
    elif risiko == "Sedang":
        peringatan = (
            '<p class="ticket-peringatan sedang">Perhatian: permintaan diperkirakan '
            "di bawah rata-rata menu.</p>"
        )

    return f"""
    <div class="ticket {kelas}{' kompak' if kompak else ''}">
      <div class="ticket-head">
        <p class="ticket-eyebrow">Tiket Target Masak · AI</p>
        <span class="risk-badge {kelas}">Risiko {e(risiko)}</span>
      </div>
      <p class="ticket-kondisi">{e(kondisi)}</p>
      <div class="ticket-main">
        <div>
          <p class="ticket-label">Rekomendasi masak optimal</p>
          <p class="ticket-angka">{int(hasil['rekomendasi_masak'])}<span class="ticket-satuan">porsi</span></p>
        </div>
        <div class="ticket-fakta">
          <div><p class="fakta-label">Prediksi terjual</p><p class="fakta-nilai">{int(hasil['prediksi_terjual'])} porsi</p></div>
          <div><p class="fakta-label">Cadangan aman</p><p class="fakta-nilai">+{int(hasil['cadangan_aman'])} porsi</p></div>
          <div><p class="fakta-label">Rata-rata menu</p><p class="fakta-nilai">{format_desimal(hasil['rata_rata_menu'])} porsi</p></div>
        </div>
      </div>
      <div class="ticket-perforasi" role="presentation"></div>
      {peringatan}
      <p class="ticket-saran"><span class="ticket-saran-label">Saran tindakan</span>{e(hasil['saran_aksi'])}</p>
      <p class="ticket-catatan">Prediksi AI adalah alat bantu keputusan (human-in-the-loop); staf tetap dapat menyesuaikan jumlah masak di lapangan.</p>
    </div>
    """


# ---------------------------------------------------------------------------
# Akses basis data
# ---------------------------------------------------------------------------
@contextmanager
def koneksi_db():
    """Membuka koneksi SQLite dan memastikan koneksi selalu ditutup."""
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


def siapkan_basis_data() -> None:
    """Membuat tabel bila belum ada dan mengisi data demo bila basis data kosong."""
    init_db()
    with koneksi_db() as conn:
        jumlah_user = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        jumlah_menu = conn.execute("SELECT COUNT(*) FROM menus").fetchone()[0]
    if jumlah_user == 0 or jumlah_menu == 0:
        seed_all()


def autentikasi(email: str, password: str) -> dict | None:
    """Memeriksa email & password terhadap hash tersimpan di tabel users."""
    with koneksi_db() as conn:
        baris = conn.execute(
            "SELECT id, nama, email, password_hash, role FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    if baris is None or not verify_password(password, baris["password_hash"]):
        return None
    return {
        "id": baris["id"],
        "nama": baris["nama"],
        "email": baris["email"],
        "role": baris["role"],
    }


def ambil_menu() -> list[dict]:
    """Mengambil seluruh menu terurut berdasarkan id."""
    with koneksi_db() as conn:
        baris = conn.execute(
            "SELECT id, kode_menu, nama_menu, biaya_per_porsi, harga_jual, updated_at "
            "FROM menus ORDER BY id"
        ).fetchall()
    return [dict(r) for r in baris]


def ambil_riwayat_shift() -> list[dict]:
    """Mengambil catatan shift beserta nama menu, biaya, kerugian, dan pencatat."""
    with koneksi_db() as conn:
        baris = conn.execute(
            """
            SELECT l.id, l.tanggal, l.hari, l.shift, l.cuaca, l.ada_promo,
                   m.id AS menu_id, m.nama_menu, m.biaya_per_porsi,
                   l.jumlah_dimasak, l.jumlah_terjual, l.jumlah_sisa,
                   (l.jumlah_sisa * m.biaya_per_porsi) AS estimasi_kerugian,
                   u.nama AS dicatat_oleh_nama, l.dicatat_oleh, l.created_at
            FROM shift_logs l
            JOIN menus m ON m.id = l.menu_id
            JOIN users u ON u.id = l.dicatat_oleh
            ORDER BY l.tanggal DESC, l.created_at DESC, l.id DESC
            """
        ).fetchall()
    return [dict(r) for r in baris]


def simpan_log_shift(
    menu_id: int,
    tanggal: date,
    shift: str,
    cuaca: str,
    ada_promo: bool,
    jumlah_dimasak: int,
    jumlah_terjual: int,
    dicatat_oleh: int,
) -> int:
    """Menyimpan satu catatan shift; jumlah sisa dihitung dari dimasak - terjual."""
    tanggal_iso = tanggal.isoformat()
    hari = NAMA_HARI[tanggal.weekday()]
    jumlah_sisa = int(jumlah_dimasak) - int(jumlah_terjual)
    with koneksi_db() as conn:
        with conn:
            kursor = conn.execute(
                """
                INSERT INTO shift_logs (
                    menu_id, tanggal, hari, shift, cuaca, ada_promo,
                    jumlah_dimasak, jumlah_terjual, jumlah_sisa, dicatat_oleh
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(menu_id),
                    tanggal_iso,
                    hari,
                    shift,
                    cuaca,
                    1 if ada_promo else 0,
                    int(jumlah_dimasak),
                    int(jumlah_terjual),
                    jumlah_sisa,
                    int(dicatat_oleh),
                ),
            )
            return int(kursor.lastrowid)


def hapus_log_shift(log_id: int, user_id: int) -> bool:
    """Menghapus catatan shift milik pengguna; mengembalikan True bila terhapus."""
    with koneksi_db() as conn:
        with conn:
            kursor = conn.execute(
                "DELETE FROM shift_logs WHERE id = ? AND dicatat_oleh = ?",
                (int(log_id), int(user_id)),
            )
            return kursor.rowcount > 0


def validasi_menu(
    kode: str,
    nama: str,
    biaya: int,
    harga: int,
    id_dikecualikan: int | None = None,
) -> tuple[str, str]:
    """Memvalidasi isian menu dan mengembalikan (kode_rapi, nama_rapi)."""
    kode_rapi = kode.strip().upper()
    nama_rapi = " ".join(nama.split())
    if not kode_rapi:
        raise ValueError("Kode menu wajib diisi.")
    if len(kode_rapi) > 20:
        raise ValueError("Kode menu maksimal 20 karakter.")
    if not nama_rapi:
        raise ValueError("Nama menu wajib diisi.")
    if len(nama_rapi) > 60:
        raise ValueError("Nama menu maksimal 60 karakter.")
    if int(biaya) < 0:
        raise ValueError("Biaya per porsi tidak boleh negatif.")
    if int(harga) <= 0:
        raise ValueError("Harga jual harus lebih besar dari nol.")
    if int(harga) <= int(biaya):
        raise ValueError("Harga jual harus lebih besar daripada biaya per porsi.")

    with koneksi_db() as conn:
        if id_dikecualikan is None:
            duplikat_kode = conn.execute(
                "SELECT 1 FROM menus WHERE UPPER(kode_menu) = UPPER(?)", (kode_rapi,)
            ).fetchone()
            duplikat_nama = conn.execute(
                "SELECT 1 FROM menus WHERE LOWER(nama_menu) = LOWER(?)", (nama_rapi,)
            ).fetchone()
        else:
            duplikat_kode = conn.execute(
                "SELECT 1 FROM menus WHERE UPPER(kode_menu) = UPPER(?) AND id != ?",
                (kode_rapi, id_dikecualikan),
            ).fetchone()
            duplikat_nama = conn.execute(
                "SELECT 1 FROM menus WHERE LOWER(nama_menu) = LOWER(?) AND id != ?",
                (nama_rapi, id_dikecualikan),
            ).fetchone()
    if duplikat_kode:
        raise ValueError(f"Kode menu '{kode_rapi}' sudah dipakai menu lain.")
    if duplikat_nama:
        raise ValueError(f"Nama menu '{nama_rapi}' sudah terdaftar.")
    return kode_rapi, nama_rapi


def tambah_menu(kode: str, nama: str, biaya: int, harga: int) -> None:
    """Menambahkan menu baru ke basis data."""
    kode_rapi, nama_rapi = validasi_menu(kode, nama, biaya, harga)
    with koneksi_db() as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO menus (kode_menu, nama_menu, biaya_per_porsi, harga_jual, updated_at)
                VALUES (?, ?, ?, ?, datetime('now', 'localtime'))
                """,
                (kode_rapi, nama_rapi, int(biaya), int(harga)),
            )


def ubah_menu(menu_id: int, kode: str, nama: str, biaya: int, harga: int) -> None:
    """Memperbarui data menu yang sudah ada."""
    kode_rapi, nama_rapi = validasi_menu(kode, nama, biaya, harga, id_dikecualikan=menu_id)
    with koneksi_db() as conn:
        with conn:
            kursor = conn.execute(
                """
                UPDATE menus
                SET kode_menu = ?, nama_menu = ?, biaya_per_porsi = ?, harga_jual = ?,
                    updated_at = datetime('now', 'localtime')
                WHERE id = ?
                """,
                (kode_rapi, nama_rapi, int(biaya), int(harga), int(menu_id)),
            )
            if kursor.rowcount == 0:
                raise ValueError("Menu yang ingin diubah tidak ditemukan.")


def hapus_menu(menu_id: int) -> None:
    """Menghapus menu bila belum pernah dipakai pada catatan shift."""
    with koneksi_db() as conn:
        menu = conn.execute(
            "SELECT nama_menu FROM menus WHERE id = ?", (int(menu_id),)
        ).fetchone()
        if menu is None:
            raise ValueError("Menu yang ingin dihapus tidak ditemukan.")
        try:
            with conn:
                conn.execute("DELETE FROM menus WHERE id = ?", (int(menu_id),))
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                f"Menu '{menu['nama_menu']}' tidak dapat dihapus karena sudah memiliki catatan shift. "
                "Hapus catatan shift terkait terlebih dahulu."
            ) from exc


# ---------------------------------------------------------------------------
# Utilitas tampilan & data
# ---------------------------------------------------------------------------
def tampilkan_flash() -> None:
    """Menampilkan pesan umpan balik sekali saja (setelah aksi berhasil/gagal)."""
    pesan = st.session_state.pop("flash", None)
    if not pesan:
        return
    jenis, teks = pesan
    if jenis == "success":
        st.success(teks)
    elif jenis == "error":
        st.error(teks)
    elif jenis == "warning":
        st.warning(teks)
    else:
        st.info(teks)


def set_flash(jenis: str, teks: str) -> None:
    """Menyimpan pesan umpan balik untuk ditampilkan pada rerun berikutnya."""
    st.session_state["flash"] = (jenis, teks)


def df_riwayat_tampilan(riwayat: list[dict]) -> pd.DataFrame:
    """Menyusun DataFrame riwayat shift dengan kolom berbahasa Indonesia."""
    kolom = [
        "Tanggal", "Hari", "Shift", "Menu", "Cuaca", "Promo", "Dimasak",
        "Terjual", "Sisa", "Estimasi Kerugian", "Dicatat Oleh", "Waktu Catat",
    ]
    baris = []
    for r in riwayat:
        baris.append(
            {
                "Tanggal": format_tanggal(r["tanggal"]),
                "Hari": r["hari"],
                "Shift": r["shift"],
                "Menu": r["nama_menu"],
                "Cuaca": r["cuaca"],
                "Promo": "Ya" if r["ada_promo"] else "Tidak",
                "Dimasak": int(r["jumlah_dimasak"]),
                "Terjual": int(r["jumlah_terjual"]),
                "Sisa": int(r["jumlah_sisa"]),
                "Estimasi Kerugian": format_rupiah(r["estimasi_kerugian"]),
                "Dicatat Oleh": r["dicatat_oleh_nama"],
                "Waktu Catat": format_waktu(r["created_at"]),
            }
        )
    return pd.DataFrame(baris, columns=kolom)


def tampilkan_dataframe(df: pd.DataFrame, tinggi_maks: int = 440) -> None:
    """Menampilkan DataFrame lebar penuh dan rapi.

    ``width="stretch"`` adalah padanan ``use_container_width=True`` pada Streamlit 1.50.
    """
    if len(df) <= 5:
        # Tabel kecil mengikuti tinggi isi agar tidak menyisakan baris kosong.
        st.dataframe(df, hide_index=True, width="stretch")
    else:
        tinggi = max(110, min(tinggi_maks, 46 + 35 * len(df)))
        st.dataframe(df, hide_index=True, width="stretch", height=tinggi)


def hitung_ringkasan(riwayat: list[dict]) -> dict:
    """Menghitung KPI dasbor: total sisa, kerugian, menu paling boros, per menu."""
    if not riwayat:
        return {
            "jumlah_catatan": 0,
            "total_dimasak": 0,
            "total_terjual": 0,
            "total_sisa": 0,
            "total_kerugian": 0.0,
            "persen_sisa": 0.0,
            "menu_boros": None,
            "per_menu": pd.DataFrame(
                columns=["nama_menu", "dimasak", "terjual", "sisa", "kerugian"]
            ),
        }

    df = pd.DataFrame(riwayat)
    per_menu = (
        df.groupby("nama_menu", as_index=False)
        .agg(
            dimasak=("jumlah_dimasak", "sum"),
            terjual=("jumlah_terjual", "sum"),
            sisa=("jumlah_sisa", "sum"),
            kerugian=("estimasi_kerugian", "sum"),
        )
        .sort_values(["sisa", "kerugian", "nama_menu"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    total_dimasak = int(df["jumlah_dimasak"].sum())
    total_sisa = int(df["jumlah_sisa"].sum())
    menu_boros = per_menu.iloc[0].to_dict() if total_sisa > 0 else None
    return {
        "jumlah_catatan": int(len(df)),
        "total_dimasak": total_dimasak,
        "total_terjual": int(df["jumlah_terjual"].sum()),
        "total_sisa": total_sisa,
        "total_kerugian": float(df["estimasi_kerugian"].sum()),
        "persen_sisa": (total_sisa / total_dimasak * 100) if total_dimasak else 0.0,
        "menu_boros": menu_boros,
        "per_menu": per_menu,
    }


def gaya_grafik(fig: go.Figure, tinggi: int, margin_bawah: int = 8) -> go.Figure:
    """Menerapkan gaya dasar Plotly yang konsisten dengan tema aplikasi."""
    fig.update_layout(
        height=tinggi,
        margin=dict(l=12, r=20, t=56, b=margin_bawah),
        paper_bgcolor=WARNA["permukaan"],
        plot_bgcolor=WARNA["permukaan"],
        font=dict(
            family="Avenir Next, Segoe UI, Helvetica Neue, sans-serif",
            color=WARNA["tinta_2"],
            size=13,
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0,
            title_text="", font=dict(color=WARNA["tinta_2"], size=13),
        ),
        hoverlabel=dict(
            bgcolor=WARNA["permukaan"], bordercolor=WARNA["garis"],
            font=dict(color=WARNA["tinta"], size=13),
        ),
        separators=",.",
    )
    return fig


def grafik_dimasak_vs_terjual(per_menu: pd.DataFrame) -> go.Figure:
    """Grafik batang berkelompok: jumlah dimasak vs terjual per menu."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Dimasak",
            x=per_menu["nama_menu"],
            y=per_menu["dimasak"],
            marker=dict(color=WARNA["merah"], cornerradius=6),
            text=per_menu["dimasak"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>Dimasak: %{y} porsi<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Terjual",
            x=per_menu["nama_menu"],
            y=per_menu["terjual"],
            marker=dict(color=WARNA["abu"], cornerradius=6),
            text=per_menu["terjual"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>Terjual: %{y} porsi<extra></extra>",
        )
    )
    gaya_grafik(fig, tinggi=350, margin_bawah=14)
    nilai_maks = float(per_menu[["dimasak", "terjual"]].to_numpy().max()) if len(per_menu) else 0.0
    fig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.1)
    fig.update_traces(textfont=dict(color=WARNA["tinta"], size=12), textposition="outside")
    fig.update_xaxes(
        showgrid=False, linecolor=WARNA["garis"],
        tickfont=dict(color=WARNA["tinta_2"], size=13), automargin=True,
    )
    fig.update_yaxes(
        title=dict(text="Porsi", font=dict(size=12, color=WARNA["tinta_2"]), standoff=8),
        gridcolor=WARNA["garis"],
        zeroline=False,
        rangemode="tozero",
        automargin=True,
        range=[0, nilai_maks * 1.16 + 1],
        tickfont=dict(color=WARNA["tinta_2"], size=12),
    )
    return fig


def grafik_sisa_per_menu(per_menu: pd.DataFrame) -> go.Figure:
    """Grafik batang horizontal: sisa makanan per menu, terbesar di atas."""
    urut = per_menu.sort_values("sisa", ascending=True)
    # Menu dengan sisa terbanyak diberi sorotan kuning emas, sisanya merah brand.
    warna_batang = (
        [WARNA["kuning"] if i == len(urut) - 1 else WARNA["merah"] for i in range(len(urut))]
        if len(urut)
        else WARNA["merah"]
    )
    fig = go.Figure(
        go.Bar(
            x=urut["sisa"],
            y=urut["nama_menu"],
            orientation="h",
            marker=dict(color=warna_batang, cornerradius=6),
            text=urut["sisa"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Sisa: %{x} porsi<extra></extra>",
        )
    )
    gaya_grafik(fig, tinggi=350, margin_bawah=14)
    nilai_maks = float(urut["sisa"].max()) if len(urut) else 0.0
    fig.update_layout(showlegend=False)
    fig.update_traces(textfont=dict(color=WARNA["tinta"], size=12), textposition="outside")
    fig.update_xaxes(
        title=dict(text="Sisa porsi", font=dict(size=12, color=WARNA["tinta_2"]), standoff=8),
        gridcolor=WARNA["garis"],
        zeroline=False,
        rangemode="tozero",
        automargin=True,
        range=[0, nilai_maks * 1.2 + 1],
        tickfont=dict(color=WARNA["tinta_2"], size=12),
    )
    fig.update_yaxes(
        showgrid=False, automargin=True,
        tickfont=dict(color=WARNA["tinta_2"], size=13),
    )
    return fig


def grafik_contoh_evaluasi(contoh: list[dict]) -> go.Figure:
    """Grafik batang horizontal: aktual vs prediksi pada contoh data uji."""
    data = list(reversed(contoh))
    label = [f"{c['nama_menu']} · {c['hari']} {c['shift']}" for c in data]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Aktual",
            y=label,
            x=[c["aktual"] for c in data],
            orientation="h",
            marker=dict(color=WARNA["abu"], cornerradius=5),
            hovertemplate="%{y}<br>Aktual: %{x} porsi<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Prediksi",
            y=label,
            x=[c["prediksi"] for c in data],
            orientation="h",
            marker=dict(color=WARNA["merah"], cornerradius=5),
            hovertemplate="%{y}<br>Prediksi: %{x} porsi<extra></extra>",
        )
    )
    gaya_grafik(fig, tinggi=390, margin_bawah=14)
    nilai_maks = max(
        [float(c["aktual"]) for c in data] + [float(c["prediksi"]) for c in data] + [0.0]
    )
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.1)
    fig.update_xaxes(
        title=dict(text="Porsi", font=dict(size=12, color=WARNA["tinta_2"]), standoff=8),
        gridcolor=WARNA["garis"],
        zeroline=False,
        rangemode="tozero",
        automargin=True,
        range=[0, nilai_maks * 1.08 + 1],
        tickfont=dict(color=WARNA["tinta_2"], size=12),
    )
    fig.update_yaxes(
        showgrid=False, automargin=True,
        tickfont=dict(color=WARNA["tinta_2"], size=12),
    )
    return fig


def muat_metrik() -> tuple[dict | None, str | None]:
    """Membaca ml/metrics.json; mengembalikan (data, pesan_error)."""
    if not METRICS_PATH.exists():
        return None, None
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Berkas metrik tidak dapat dibaca: {exc}"
    if not isinstance(data, dict) or "mae" not in data or "r2" not in data:
        return None, "Format berkas metrik tidak sesuai. Jalankan ulang 'python ml/train_model.py'."
    return data, None


# ---------------------------------------------------------------------------
# Komponen halaman
# ---------------------------------------------------------------------------
def render_sidebar(pengguna: dict) -> None:
    """Sidebar bersih: identitas akun, navigasi sesuai peran, dan tombol keluar."""
    peran = pengguna.get("role")
    label_peran = e(LABEL_PERAN.get(peran, peran))
    kelas_peran = "manajer" if peran == "manajer" else "staf"
    if peran == "manajer":
        nav_items = NAV_MANAJER
        kunci_state = "nav_manajer"
        kode_bawaan = "dasbor"
    else:
        nav_items = NAV_STAF
        kunci_state = "nav_staf"
        kode_bawaan = "catat"
    kode_valid = [kode for kode, _ in nav_items]
    if st.session_state.get(kunci_state) not in kode_valid:
        st.session_state[kunci_state] = kode_bawaan
    navigasi_aktif = st.session_state[kunci_state]

    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand"><span class="brand-mark" aria-hidden="true">M</span>'
            '<div><span class="sidebar-brand-name">McDonald\'s</span>'
            '<span class="sidebar-brand-sub">Prediksi Produksi</span></div></div>'
            '<div class="sidebar-rule" role="presentation"></div>'
            '<div class="sidebar-akun">'
            '<p class="sidebar-label">Akun aktif</p>'
            f'<p class="sidebar-nama">{e(pengguna["nama"])}</p>'
            f'<span class="role-badge {kelas_peran}">{label_peran}</span>'
            f'<p class="sidebar-email">{e(pengguna.get("email", ""))}</p>'
            "</div>"
            '<div class="sidebar-rule" role="presentation"></div>'
            '<p class="sidebar-label">Navigasi</p>',
            unsafe_allow_html=True,
        )
        with st.container(key="sidebar_nav"):
            for kode, label in nav_items:
                kunci_nav = f"nav_aktif_{kode}" if navigasi_aktif == kode else f"nav_{kode}"
                if st.button(label, key=kunci_nav, width="stretch"):
                    st.session_state[kunci_state] = kode
                    st.rerun()
        st.markdown('<div class="sidebar-rule" role="presentation"></div>', unsafe_allow_html=True)
        with st.container(key="sidebar_keluar"):
            if st.button("Keluar", key="tombol_keluar", width="stretch"):
                st.session_state.clear()
                st.rerun()


def render_header(pengguna: dict, eyebrow: str, judul: str, deskripsi: str) -> None:
    """Menampilkan judul halaman dan pesan umpan balik di area konten utama."""
    st.markdown(
        f'<div class="page-head"><p class="eyebrow">{e(eyebrow)}</p>'
        f'<h1 class="page-title">{e(judul)}</h1>'
        f'<p class="page-desc">{e(deskripsi)}</p></div>',
        unsafe_allow_html=True,
    )
    tampilkan_flash()


def render_login() -> None:
    """Halaman masuk: memvalidasi email dan kata sandi ke tabel users."""
    tampilkan_flash()
    with st.container(key="login_layout"):
        with st.container(key="login_card"):
            st.markdown(
                '<div class="login-brand"><span class="brand-mark" aria-hidden="true">M</span>'
                '<span class="login-brand-text">McDonald\'s · Gerai Indonesia</span></div>'
                '<h1 class="login-judul">Sistem Prediksi Produksi &amp; Pengurangan Sisa Makanan</h1>'
                '<p class="login-desc">Masak tepat, sisa minim. Catat penjualan tiap shift, '
                "lihat target masak dari AI, dan tekan kerugian bahan baku gerai.</p>"
                '<div class="login-rule" role="presentation"></div>'
                '<p class="eyebrow">Masuk aman</p>'
                '<h2 class="login-kartu-judul">Masuk ke akun Anda</h2>'
                '<p class="card-desc">Gunakan email dan kata sandi yang terdaftar. '
                "Menu yang tampil menyesuaikan peran akun Anda.</p>",
                unsafe_allow_html=True,
            )
            galat = st.session_state.pop("login_error", None)
            if galat:
                st.error(galat)
            with st.form(key="form_login", border=False):
                email = st.text_input(
                    "Email",
                    placeholder="nama@mcdonalds.demo",
                    autocomplete="username",
                )
                kata_sandi = st.text_input(
                    "Kata Sandi",
                    type="password",
                    placeholder="Masukkan kata sandi",
                    autocomplete="current-password",
                )
                masuk = st.form_submit_button("Masuk", type="primary", width="stretch")

            if masuk:
                email_bersih = (email or "").strip()
                if not email_bersih or not kata_sandi:
                    st.session_state["login_error"] = (
                        "Email dan kata sandi wajib diisi. Silakan lengkapi kedua kolom."
                    )
                    st.rerun()
                pengguna = autentikasi(email_bersih, kata_sandi)
                if pengguna is None:
                    st.session_state["login_error"] = (
                        "Email atau kata sandi salah. Periksa kembali penulisan email "
                        "dan kata sandi Anda, lalu coba lagi."
                    )
                    st.rerun()
                st.session_state.pop("login_error", None)
                st.session_state["user"] = pengguna
                if pengguna["role"] == "manajer":
                    st.session_state["nav_manajer"] = "dasbor"
                else:
                    st.session_state["nav_staf"] = "catat"
                set_flash(
                    "success",
                    f"Selamat datang, {pengguna['nama']}. "
                    f"Anda masuk sebagai {LABEL_PERAN[pengguna['role']]}.",
                )
                st.rerun()

            st.markdown(
                '<div class="login-divider" role="presentation"></div>'
                '<div class="login-catatan">'
                "<p><strong>Akun demo untuk referensi</strong><br>"
                "Staf Dapur &middot; staf@mcdonalds.demo / staf123<br>"
                "Manajer Gerai &middot; manajer@mcdonalds.demo / manajer123</p>"
                "</div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Ruang Staf Dapur
# ---------------------------------------------------------------------------
def render_halaman_staf(pengguna: dict) -> None:
    """Halaman staf dapur: form pencatatan + target AI, atau riwayat & koreksi."""
    aktif = st.session_state.get("nav_staf", "catat")
    if aktif not in ("catat", "riwayat"):
        aktif = "catat"
        st.session_state["nav_staf"] = aktif
    if aktif == "catat":
        render_header(
            pengguna,
            eyebrow="Ruang Staf Dapur",
            judul="Catat Penjualan Shift",
            deskripsi="Catat hasil penjualan dan sisa makanan tiap shift. Sisa porsi dan estimasi kerugian rupiah dihitung otomatis.",
        )
    else:
        render_header(
            pengguna,
            eyebrow="Ruang Staf Dapur",
            judul="Riwayat Catatan Shift",
            deskripsi="Tinjau, filter, dan koreksi catatan penjualan serta sisa makanan yang tersimpan di basis data gerai.",
        )
    try:
        menus = ambil_menu()
        riwayat = ambil_riwayat_shift()
    except sqlite3.Error as exc:
        st.error(f"Data gerai gagal dimuat dari basis data: {exc}")
        return

    if not menus:
        st.markdown(
            html_kosong(
                "Belum ada menu yang tersedia",
                "Minta Manajer Gerai menambahkan menu terlebih dahulu melalui halaman Kelola Menu.",
            ),
            unsafe_allow_html=True,
        )
        return

    nama_menu_opsi = [m["nama_menu"] for m in menus]

    # ------------------------- Form pencatatan shift -------------------------
    if aktif == "catat":
        peta_menu = {m["nama_menu"]: m for m in menus}
        kolom_form, kolom_ai = st.columns([1.42, 1], gap="large")

        with kolom_form:
            with st.container(border=True, key="kartu_form_staf"):
                st.markdown(
                    '<p class="eyebrow">Form pencatatan</p>'
                    '<h2 class="card-title">Penjualan &amp; sisa makanan</h2>'
                    '<p class="card-desc">Isi hasil satu shift untuk satu menu. '
                    "Sisa dan estimasi kerugian langsung terhitung sebelum disimpan.</p>",
                    unsafe_allow_html=True,
                )
                baris1, baris2 = st.columns(2, gap="small")
                with baris1:
                    tanggal = st.date_input(
                        "Tanggal shift",
                        value=date.today(),
                        max_value=date.today(),
                        format="DD/MM/YYYY",
                        key="st_tanggal",
                    )
                with baris2:
                    shift = st.selectbox("Waktu shift", SHIFT_VALID, key="st_shift")
                hari = NAMA_HARI[tanggal.weekday()]
                st.markdown(
                    f'<p class="form-note">Hari <strong>{e(hari)}</strong> dihitung otomatis dari tanggal.</p>',
                    unsafe_allow_html=True,
                )

                menu_nama = st.selectbox("Menu", nama_menu_opsi, key="st_menu")
                menu_terpilih = peta_menu[menu_nama]

                baris3, baris4 = st.columns(2, gap="small")
                with baris3:
                    cuaca = st.selectbox("Kondisi cuaca", CUACA_VALID, key="st_cuaca")
                with baris4:
                    ada_promo = st.checkbox("Ada promo pada shift ini", key="st_promo")

                baris5, baris6 = st.columns(2, gap="small")
                with baris5:
                    jumlah_dimasak = int(
                        st.number_input(
                            "Jumlah dimasak (porsi)",
                            min_value=0,
                            max_value=100000,
                            value=40,
                            step=1,
                            key="st_dimasak",
                        )
                    )
                with baris6:
                    jumlah_terjual = int(
                        st.number_input(
                            "Jumlah terjual (porsi)",
                            min_value=0,
                            max_value=100000,
                            value=35,
                            step=1,
                            key="st_terjual",
                        )
                    )

                valid = jumlah_dimasak >= 1 and jumlah_terjual <= jumlah_dimasak
                jumlah_sisa = max(jumlah_dimasak - jumlah_terjual, 0) if valid else 0
                estimasi_kerugian = jumlah_sisa * int(menu_terpilih["biaya_per_porsi"])

                st.markdown(
                    f'<div class="hitung-box{" tidak-valid" if not valid else ""}">'
                    f'<div><p class="hitung-label">Sisa makanan</p>'
                    f'<p class="hitung-nilai">{jumlah_sisa}<span>porsi</span></p></div>'
                    f'<div><p class="hitung-label">Estimasi kerugian</p>'
                    f'<p class="hitung-nilai kerugian">{format_rupiah(estimasi_kerugian)}</p></div>'
                    "</div>"
                    f'<p class="form-note">Estimasi kerugian = sisa porsi × biaya bahan '
                    f"{format_rupiah(menu_terpilih['biaya_per_porsi'])} per porsi "
                    f"(harga jual {format_rupiah(menu_terpilih['harga_jual'])}).</p>",
                    unsafe_allow_html=True,
                )

                if jumlah_dimasak < 1:
                    st.error("Jumlah dimasak harus minimal 1 porsi.")
                elif jumlah_terjual > jumlah_dimasak:
                    st.error("Jumlah terjual melebihi jumlah dimasak. Periksa kembali angka sebelum menyimpan.")

                if st.button("Simpan catatan shift", key="simpan_shift", type="primary", width="stretch"):
                    if jumlah_dimasak < 1:
                        st.error("Catatan belum disimpan: jumlah dimasak harus minimal 1 porsi.")
                    elif jumlah_terjual > jumlah_dimasak:
                        st.error("Catatan belum disimpan: jumlah terjual tidak boleh melebihi jumlah dimasak.")
                    else:
                        try:
                            simpan_log_shift(
                                menu_id=menu_terpilih["id"],
                                tanggal=tanggal,
                                shift=shift,
                                cuaca=cuaca,
                                ada_promo=ada_promo,
                                jumlah_dimasak=jumlah_dimasak,
                                jumlah_terjual=jumlah_terjual,
                                dicatat_oleh=pengguna["id"],
                            )
                        except sqlite3.Error as exc:
                            st.error(
                                f"Catatan gagal disimpan karena kendala basis data: {exc}. "
                                "Silakan coba simpan sekali lagi."
                            )
                        else:
                            # Parameter shift dan menu dipertahankan agar staf dapat langsung mencatat menu berikutnya
                            set_flash(
                                "success",
                                f"Catatan {menu_nama} shift {shift} ({format_tanggal(tanggal.isoformat())}) tersimpan. "
                                f"Sisa {jumlah_sisa} porsi dengan estimasi kerugian {format_rupiah(estimasi_kerugian)}.",
                            )
                            st.rerun()

        # ------------------------- Target masak dari AI -------------------------
        with kolom_ai:
            try:
                hasil_ai = prediksi_produksi(menu_nama, hari, shift, cuaca, ada_promo)
            except (ValueError, ModelGagalDimuatError) as exc:
                st.markdown(
                    html_kosong(
                        "Target masak AI belum tersedia",
                        f"{exc} Catatan penjualan tetap dapat disimpan seperti biasa.",
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(html_tiket(hasil_ai, kompak=True), unsafe_allow_html=True)
        return

    # ------------------------- Riwayat catatan shift -------------------------
    if not riwayat:
        st.markdown(
            html_kosong(
                "Belum ada catatan shift",
                "Catatan yang Anda simpan melalui formulir Catat Penjualan akan muncul di sini. "
                "Mulai dengan mencatat shift pertama hari ini.",
            ),
            unsafe_allow_html=True,
        )
        return

    filter1, filter2, filter3 = st.columns([2.2, 2.2, 1.2], gap="small", vertical_alignment="bottom")
    with filter1:
        filter_menu = st.selectbox(
            "Filter menu",
            ["Semua menu"] + nama_menu_opsi,
            key="filter_menu_staf",
        )
    with filter2:
        filter_shift = st.selectbox(
            "Filter shift",
            ["Semua shift"] + list(SHIFT_VALID),
            key="filter_shift_staf",
        )
    with filter3:
        if st.button("Reset filter", key="reset_filter_staf", width="stretch"):
            st.session_state.pop("filter_menu_staf", None)
            st.session_state.pop("filter_shift_staf", None)
            st.rerun()

    riwayat_tampil = [
        r
        for r in riwayat
        if (filter_menu == "Semua menu" or r["nama_menu"] == filter_menu)
        and (filter_shift == "Semua shift" or r["shift"] == filter_shift)
    ]

    if not riwayat_tampil:
        st.markdown(
            html_kosong(
                "Tidak ada catatan yang cocok",
                f"Tidak ditemukan catatan untuk menu '{filter_menu}' pada shift '{filter_shift}'. "
                "Gunakan tombol Reset filter untuk menampilkan seluruh catatan.",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Menampilkan {len(riwayat_tampil)} dari {len(riwayat)} catatan shift.")
        tampilkan_dataframe(df_riwayat_tampilan(riwayat_tampil))

    # ------------------------- Koreksi (hapus) catatan milik staf -------------------------
    catatan_saya = [r for r in riwayat if r["dicatat_oleh"] == pengguna["id"]]
    st.markdown(
        '<div class="section-head"><h2 class="section-title">Koreksi catatan shift</h2>'
        '<p class="section-desc">Hapus catatan yang salah input. Catatan hanya dapat dihapus '
        "oleh staf yang mencatatnya.</p></div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True, key="kartu_koreksi_shift"):
        if not catatan_saya:
            st.markdown(
                '<p class="card-desc">Belum ada catatan milik Anda yang dapat dikoreksi.</p>',
                unsafe_allow_html=True,
            )
        else:
            opsi_hapus = {
                r["id"]: (
                    f"#{r['id']} · {format_tanggal(r['tanggal'])} · {r['shift']} · {r['nama_menu']} · "
                    f"{r['jumlah_dimasak']} dimasak / {r['jumlah_terjual']} terjual / {r['jumlah_sisa']} sisa"
                )
                for r in catatan_saya
            }
            pilih_id = st.selectbox(
                "Pilih catatan yang ingin dihapus",
                options=list(opsi_hapus.keys()),
                format_func=lambda i: opsi_hapus[i],
                key="hapus_log_id",
            )
            yakin = st.checkbox(
                "Saya yakin menghapus catatan ini secara permanen",
                key=f"hapus_log_yakin_{pilih_id}",
            )
            if st.button("Hapus catatan terpilih", key="tombol_hapus_log", width="stretch"):
                if not yakin:
                    st.error("Catatan belum dihapus: centang konfirmasi terlebih dahulu.")
                else:
                    try:
                        terhapus = hapus_log_shift(pilih_id, pengguna["id"])
                    except sqlite3.Error as exc:
                        st.error(f"Catatan gagal dihapus karena kendala basis data: {exc}")
                    else:
                        if terhapus:
                            st.session_state.pop("hapus_log_id", None)
                            set_flash("success", f"Catatan shift #{pilih_id} telah dihapus permanen.")
                            st.rerun()
                        else:
                            st.error("Catatan tidak ditemukan atau bukan milik Anda.")


# ---------------------------------------------------------------------------
# Ruang Manajer Gerai
# ---------------------------------------------------------------------------
def render_halaman_manajer(pengguna: dict) -> None:
    """Halaman manajer gerai: judul mengikuti menu navigasi di sidebar."""
    kode_valid = [kode for kode, _ in NAV_MANAJER]
    if st.session_state.get("nav_manajer") not in kode_valid:
        st.session_state["nav_manajer"] = kode_valid[0]
    navigasi_aktif = st.session_state["nav_manajer"]
    judul, deskripsi = JUDUL_MANAJER.get(navigasi_aktif, JUDUL_MANAJER["dasbor"])

    render_header(
        pengguna,
        eyebrow="Ruang Manajer Gerai",
        judul=judul,
        deskripsi=deskripsi,
    )
    try:
        menus = ambil_menu()
        riwayat = ambil_riwayat_shift()
    except sqlite3.Error as exc:
        st.error(f"Data gerai gagal dimuat dari basis data: {exc}")
        return

    if navigasi_aktif == "dasbor":
        render_dasbor_manajer(riwayat)
    elif navigasi_aktif == "prediksi":
        render_prediksi_manajer(menus)
    elif navigasi_aktif == "menu":
        render_kelola_menu(menus)
    else:
        render_evaluasi_model()


def render_dasbor_manajer(riwayat: list[dict]) -> None:
    """Tab dasbor: kartu KPI, grafik Plotly, dan tabel catatan shift terbaru."""
    ringkasan = hitung_ringkasan(riwayat)

    kolom1, kolom2, kolom3 = st.columns(3, gap="medium")
    with kolom1:
        if ringkasan["jumlah_catatan"]:
            sub = (
                f"{format_desimal(ringkasan['persen_sisa'])}% dari "
                f"{ringkasan['total_dimasak']} porsi dimasak"
            )
        else:
            sub = "Belum ada produksi tercatat"
        st.markdown(
            html_kpi("Total sisa porsi", f"{ringkasan['total_sisa']}", sub, unit="porsi"),
            unsafe_allow_html=True,
        )
    with kolom2:
        if ringkasan["jumlah_catatan"]:
            sub = (
                f"Dari {ringkasan['total_sisa']} porsi sisa × biaya bahan per porsi"
            )
        else:
            sub = "Belum ada kerugian tercatat"
        st.markdown(
            html_kpi(
                "Estimasi kerugian",
                format_rupiah(ringkasan["total_kerugian"]),
                sub,
                kelas="kuning",
            ),
            unsafe_allow_html=True,
        )
    with kolom3:
        menu_boros = ringkasan["menu_boros"]
        if menu_boros:
            st.markdown(
                html_kpi(
                    "Menu paling boros",
                    e(menu_boros["nama_menu"]),
                    f"{int(menu_boros['sisa'])} porsi sisa · {format_rupiah(menu_boros['kerugian'])}",
                    teks=True,
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                html_kpi(
                    "Menu paling boros",
                    "Belum ada",
                    "Semua menu habis terjual atau belum ada catatan",
                    teks=True,
                ),
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="section-head"><h2 class="section-title">Perbandingan produksi &amp; sisa makanan</h2>'
        '<p class="section-desc">Angka dihitung dari seluruh catatan shift yang tersimpan di basis data.</p></div>',
        unsafe_allow_html=True,
    )

    if not ringkasan["jumlah_catatan"]:
        st.markdown(
            html_kosong(
                "Belum ada data untuk ditampilkan",
                "Dasbor akan terisi setelah Staf Dapur mencatat penjualan dan sisa makanan shift. "
                "Minta Staf Dapur masuk melalui halaman login lalu mencatat shift pertama.",
            ),
            unsafe_allow_html=True,
        )
        return

    per_menu = ringkasan["per_menu"]
    kiri, kanan = st.columns([1.35, 1], gap="large")
    with kiri:
        with st.container(border=True, key="kartu_grafik_dimemasak"):
            st.markdown(
                '<h3 class="card-title">Jumlah dimasak vs terjual</h3>'
                '<p class="card-desc">Total porsi per menu. Selisih keduanya adalah sisa makanan.</p>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                grafik_dimasak_vs_terjual(per_menu),
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
                key="grafik_dimasak_terjual",
            )
    with kanan:
        with st.container(border=True, key="kartu_grafik_sisa"):
            st.markdown(
                '<h3 class="card-title">Sisa makanan per menu</h3>'
                '<p class="card-desc">Diurutkan dari sisa porsi terbanyak sebagai prioritas evaluasi.</p>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                grafik_sisa_per_menu(per_menu),
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
                key="grafik_sisa_menu",
            )

    st.markdown(
        '<div class="section-head"><h2 class="section-title">Catatan shift terbaru</h2>'
        '<p class="section-desc">Lima catatan terakhir yang tercatat pada basis data gerai.</p></div>',
        unsafe_allow_html=True,
    )
    tampilkan_dataframe(df_riwayat_tampilan(riwayat[:5]), tinggi_maks=250)


def render_prediksi_manajer(menus: list[dict]) -> None:
    """Tab prediksi produksi AI: form parameter shift dan tiket target masak."""
    daftar_menu = [m["nama_menu"] for m in menus]
    menu_default = next((nama for nama in daftar_menu if nama in NAMA_MENU_VALID), None)
    if menu_default is None:
        menu_default = daftar_menu[0] if daftar_menu else None

    # Siapkan hasil awal memakai parameter bawaan agar tab langsung informatif
    if "prediksi_hasil" not in st.session_state and "prediksi_galat" not in st.session_state:
        if menu_default is not None:
            try:
                st.session_state["prediksi_hasil"] = prediksi_produksi(
                    menu_default, "Sabtu", "Siang", "Cerah", True
                )
            except (ValueError, ModelGagalDimuatError) as exc:
                st.session_state["prediksi_galat"] = str(exc)

    kolom_input, kolom_hasil = st.columns([1, 1.38], gap="large")

    with kolom_input:
        with st.container(border=True, key="kartu_prediksi"):
            st.markdown(
                '<p class="eyebrow">Parameter shift</p>'
                '<h2 class="card-title">Atur kondisi prediksi</h2>'
                '<p class="card-desc">Pilih menu, hari, shift, cuaca, dan status promo sebelum produksi dimulai, lalu lihat target masak optimal dari model RandomForest.</p>',
                unsafe_allow_html=True,
            )
            with st.form(key="form_prediksi", border=False):
                if daftar_menu:
                    nama_menu = st.selectbox(
                        "Nama menu",
                        daftar_menu,
                        index=daftar_menu.index(menu_default) if menu_default in daftar_menu else 0,
                        key="pred_menu",
                    )
                else:
                    nama_menu = None
                    st.error("Belum ada menu. Tambahkan menu melalui tab Kelola Menu.")
                baris1, baris2 = st.columns(2, gap="small")
                with baris1:
                    hari = st.selectbox(
                        "Hari", HARI_VALID, index=HARI_VALID.index("Sabtu"), key="pred_hari"
                    )
                with baris2:
                    shift = st.selectbox(
                        "Shift", SHIFT_VALID, index=SHIFT_VALID.index("Siang"), key="pred_shift"
                    )
                baris3, baris4 = st.columns(2, gap="small")
                with baris3:
                    cuaca = st.selectbox(
                        "Cuaca", CUACA_VALID, index=CUACA_VALID.index("Cerah"), key="pred_cuaca"
                    )
                with baris4:
                    st.markdown('<div class="spacer-field" aria-hidden="true"></div>', unsafe_allow_html=True)
                    ada_promo = st.checkbox("Ada promo", value=True, key="pred_promo")
                kirim = st.form_submit_button(
                    "Hitung target masak", type="primary", width="stretch"
                )
                if kirim:
                    if nama_menu is None:
                        st.session_state["prediksi_galat"] = "Pilih menu terlebih dahulu."
                        st.session_state.pop("prediksi_hasil", None)
                    else:
                        try:
                            st.session_state["prediksi_hasil"] = prediksi_produksi(
                                nama_menu, hari, shift, cuaca, ada_promo
                            )
                            st.session_state.pop("prediksi_galat", None)
                        except (ValueError, ModelGagalDimuatError) as exc:
                            st.session_state["prediksi_galat"] = str(exc)
                            st.session_state.pop("prediksi_hasil", None)
            st.markdown(
                '<p class="form-note">Model memakai 5 fitur: nama menu, hari, shift, cuaca, dan status promo. '
                "Hasil bersifat saran, bukan aturan kaku.</p>",
                unsafe_allow_html=True,
            )

    with kolom_hasil:
        galat = st.session_state.get("prediksi_galat")
        hasil = st.session_state.get("prediksi_hasil")
        if galat:
            pesan_galat = galat.strip()
            if not pesan_galat.endswith("."):
                pesan_galat += "."
            st.markdown(
                html_kosong(
                    "Prediksi belum dapat dihitung",
                    f"{pesan_galat} Menu baru yang belum dikenali model tetap dapat dicatat "
                    "penjualannya oleh staf, dan model dapat dilatih ulang dengan 'python ml/train_model.py'.",
                ),
                unsafe_allow_html=True,
            )
        elif hasil:
            st.markdown(html_tiket(hasil), unsafe_allow_html=True)
        else:
            st.markdown(
                html_kosong(
                    "Belum ada hasil prediksi",
                    "Pilih parameter shift di sebelah kiri lalu tekan tombol Hitung target masak.",
                ),
                unsafe_allow_html=True,
            )


def render_kelola_menu(menus: list[dict]) -> None:
    """Tab kelola menu: tabel menu, tambah, ubah, dan hapus (CRUD)."""
    st.markdown(
        '<div class="section-head rapat-atas"><h2 class="section-title">Daftar menu &amp; biaya bahan</h2>'
        '<p class="section-desc">Biaya per porsi dipakai untuk menghitung estimasi kerugian sisa makanan.</p></div>',
        unsafe_allow_html=True,
    )

    if menus:
        df_menu = pd.DataFrame(
            [
                {
                    "Kode": m["kode_menu"],
                    "Nama Menu": m["nama_menu"],
                    "Biaya per Porsi": format_rupiah(m["biaya_per_porsi"]),
                    "Harga Jual": format_rupiah(m["harga_jual"]),
                    "Margin per Porsi": format_rupiah(int(m["harga_jual"]) - int(m["biaya_per_porsi"])),
                    "Terakhir Diperbarui": format_waktu(m["updated_at"]),
                }
                for m in menus
            ]
        )
        with st.container(border=True, key="kartu_tabel_menu"):
            tampilkan_dataframe(df_menu, tinggi_maks=280)
    else:
        st.markdown(
            html_kosong(
                "Belum ada menu",
                "Tambahkan menu pertama melalui formulir Tambah menu baru di bawah ini.",
            ),
            unsafe_allow_html=True,
        )

    kolom_tambah, kolom_ubah = st.columns(2, gap="large")

    with kolom_tambah:
        with st.container(border=True, key="kartu_tambah_menu"):
            st.markdown(
                '<p class="eyebrow">Tambah</p>'
                '<h3 class="card-title">Menu baru</h3>'
                '<p class="card-desc">Harga jual harus lebih besar daripada biaya per porsi.</p>',
                unsafe_allow_html=True,
            )
            versi_tambah = int(st.session_state.get("versi_tambah_menu", 0))
            with st.form(key=f"form_tambah_menu_{versi_tambah}", border=False):
                kode_baru = st.text_input(
                    "Kode menu", placeholder="Contoh: PAI-01", key=f"tambah_kode_{versi_tambah}"
                )
                nama_baru = st.text_input(
                    "Nama menu", placeholder="Contoh: Pie Apel", key=f"tambah_nama_{versi_tambah}"
                )
                biaya_baru = st.number_input(
                    "Biaya per porsi (Rp)", min_value=0, max_value=10000000, value=5000,
                    step=500, format="%d", key=f"tambah_biaya_{versi_tambah}",
                )
                harga_baru = st.number_input(
                    "Harga jual (Rp)", min_value=0, max_value=10000000, value=15000,
                    step=500, format="%d", key=f"tambah_harga_{versi_tambah}",
                )
                simpan_baru = st.form_submit_button(
                    "Tambahkan menu", type="primary", width="stretch"
                )
                if simpan_baru:
                    try:
                        tambah_menu(kode_baru, nama_baru, int(biaya_baru), int(harga_baru))
                    except (ValueError, sqlite3.Error) as exc:
                        st.error(f"Menu belum ditambahkan: {exc}")
                    else:
                        # Naikkan versi form agar isian kembali kosong untuk menu berikutnya
                        st.session_state["versi_tambah_menu"] = versi_tambah + 1
                        set_flash("success", f"Menu '{nama_baru.strip()}' berhasil ditambahkan.")
                        st.rerun()

    with kolom_ubah:
        with st.container(border=True, key="kartu_ubah_menu"):
            st.markdown(
                '<p class="eyebrow">Ubah</p>'
                '<h3 class="card-title">Perbarui menu</h3>'
                '<p class="card-desc">Pilih menu, ubah data yang perlu, lalu simpan perubahan.</p>',
                unsafe_allow_html=True,
            )
            if not menus:
                st.caption("Belum ada menu yang dapat diubah.")
            else:
                peta_id = {m["id"]: m for m in menus}
                opsi_id = list(peta_id.keys())
                # Setelah penyimpanan, pertahankan menu yang barusan diubah sebagai pilihan
                id_bertahan = st.session_state.pop("edit_menu_pilih_bertahan", None)
                if id_bertahan in opsi_id:
                    st.session_state.pop("edit_menu_pilih", None)
                    indeks_edit = opsi_id.index(id_bertahan)
                else:
                    indeks_edit = 0
                menu_id_pilih = st.selectbox(
                    "Pilih menu yang diubah",
                    options=opsi_id,
                    index=indeks_edit,
                    format_func=lambda i: f"{peta_id[i]['nama_menu']} ({peta_id[i]['kode_menu']})",
                    key="edit_menu_pilih",
                )
                menu_edit = peta_id[menu_id_pilih]
                with st.form(key=f"form_ubah_menu_{menu_id_pilih}", border=False):
                    kode_edit = st.text_input(
                        "Kode menu", value=menu_edit["kode_menu"], key=f"edit_kode_{menu_id_pilih}"
                    )
                    nama_edit = st.text_input(
                        "Nama menu", value=menu_edit["nama_menu"], key=f"edit_nama_{menu_id_pilih}"
                    )
                    biaya_edit = st.number_input(
                        "Biaya per porsi (Rp)", min_value=0, max_value=10000000,
                        value=int(menu_edit["biaya_per_porsi"]), step=500, format="%d",
                        key=f"edit_biaya_{menu_id_pilih}",
                    )
                    harga_edit = st.number_input(
                        "Harga jual (Rp)", min_value=0, max_value=10000000,
                        value=int(menu_edit["harga_jual"]), step=500, format="%d",
                        key=f"edit_harga_{menu_id_pilih}",
                    )
                    simpan_ubah = st.form_submit_button(
                        "Simpan perubahan", type="primary", width="stretch"
                    )
                    if simpan_ubah:
                        try:
                            ubah_menu(
                                menu_id_pilih, kode_edit, nama_edit, int(biaya_edit), int(harga_edit)
                            )
                        except (ValueError, sqlite3.Error) as exc:
                            st.error(f"Perubahan belum disimpan: {exc}")
                        else:
                            st.session_state["edit_menu_pilih_bertahan"] = menu_id_pilih
                            set_flash("success", f"Menu '{nama_edit.strip()}' berhasil diperbarui.")
                            st.rerun()

    st.markdown(
        '<div class="section-head"><h2 class="section-title">Hapus menu</h2>'
        '<p class="section-desc">Penghapusan bersifat permanen. Menu yang sudah memiliki catatan shift '
        "tidak dapat dihapus.</p></div>",
        unsafe_allow_html=True,
    )
    with st.container(border=True, key="kartu_hapus_menu"):
        if not menus:
            st.markdown(
                '<p class="card-desc">Belum ada menu yang dapat dihapus.</p>',
                unsafe_allow_html=True,
            )
        else:
            peta_hapus = {m["id"]: m for m in menus}
            hapus_id = st.selectbox(
                "Pilih menu yang ingin dihapus",
                options=list(peta_hapus.keys()),
                format_func=lambda i: f"{peta_hapus[i]['nama_menu']} ({peta_hapus[i]['kode_menu']})",
                key="hapus_menu_pilih",
            )
            nama_hapus = peta_hapus[hapus_id]["nama_menu"]
            st.markdown(
                f'<p class="form-note">Menghapus menu <strong>{e(nama_hapus)}</strong> bersifat permanen. '
                "Menu yang sudah memiliki catatan shift tidak dapat dihapus.</p>",
                unsafe_allow_html=True,
            )
            yakin_hapus = st.checkbox(
                f"Saya yakin menghapus menu '{nama_hapus}' secara permanen",
                key=f"hapus_menu_yakin_{hapus_id}",
            )
            if st.button(f"Hapus menu {nama_hapus}", key="hapus_menu_btn", width="stretch"):
                if not yakin_hapus:
                    st.error(f"Menu '{nama_hapus}' belum dihapus: centang konfirmasi terlebih dahulu.")
                else:
                    try:
                        hapus_menu(hapus_id)
                    except (ValueError, sqlite3.Error) as exc:
                        st.error(f"Menu belum dapat dihapus: {exc}")
                    else:
                        st.session_state.pop("hapus_menu_pilih", None)
                        st.session_state.pop("edit_menu_pilih", None)
                        st.session_state.pop("filter_menu_staf", None)
                        set_flash("success", f"Menu '{nama_hapus}' telah dihapus permanen.")
                        st.rerun()


def render_evaluasi_model() -> None:
    """Tab evaluasi model AI: metrik MAE/R2, tabel aktual vs prediksi, grafik."""
    metrics, galat = muat_metrik()
    if galat:
        st.error(galat)
        return
    if metrics is None:
        st.markdown(
            html_kosong(
                "Metrik evaluasi belum tersedia",
                "Berkas ml/metrics.json belum ada. Jalankan 'python ml/train_model.py' dari terminal, "
                "lalu muat ulang halaman ini.",
            ),
            unsafe_allow_html=True,
        )
        return

    try:
        mae = float(metrics["mae"])
        r2 = float(metrics["r2"])
        rmse = float(metrics.get("rmse", 0.0))
        contoh = list(metrics.get("contoh_prediksi", []))
        jumlah_total = int(metrics.get("jumlah_data_total", 0))
        jumlah_latih = int(metrics.get("jumlah_data_latih", 0))
        jumlah_uji = int(metrics.get("jumlah_data_uji", 0))
    except (TypeError, ValueError) as exc:
        st.error(f"Metrik evaluasi tidak dapat ditampilkan karena formatnya tidak sesuai: {exc}")
        return

    kolom1, kolom2, kolom3 = st.columns(3, gap="medium")
    with kolom1:
        st.markdown(
            html_kpi(
                "MAE",
                format_desimal(mae, 2),
                "Rata-rata selisih absolut prediksi vs penjualan aktual. Semakin kecil semakin baik.",
                unit="porsi",
            ),
            unsafe_allow_html=True,
        )
    with kolom2:
        st.markdown(
            html_kpi(
                "R²",
                format_desimal(r2, 2),
                "Proporsi variasi penjualan yang dijelaskan model. Semakin dekat 1 semakin baik.",
                kelas="kuning",
            ),
            unsafe_allow_html=True,
        )
    with kolom3:
        st.markdown(
            html_kpi(
                "RMSE",
                format_desimal(rmse, 2),
                "Akar rata-rata kuadrat galat; menghukum kesalahan prediksi yang besar.",
                unit="porsi",
            ),
            unsafe_allow_html=True,
        )

    info_model = (
        f"Model {metrics.get('model', 'RandomForestRegressor')} · "
        f"{jumlah_total} baris data ({jumlah_latih} latih / {jumlah_uji} uji, split 80/20) · "
        f"dibuat {format_waktu(metrics.get('dibuat_pada', ''))}"
    )
    st.caption(info_model)

    if not contoh:
        st.markdown(
            html_kosong(
                "Contoh prediksi belum tersedia",
                "Berkas metrik tidak memuat daftar contoh_prediksi. Jalankan ulang 'python ml/train_model.py'.",
            ),
            unsafe_allow_html=True,
        )
        return

    with st.container(border=True, key="kartu_eval_tabel"):
        st.markdown(
            '<h3 class="card-title">Contoh penjualan aktual vs prediksi</h3>'
            f'<p class="card-desc">{len(contoh)} contoh baris dari data uji, lengkap dengan selisih prediksinya.</p>',
            unsafe_allow_html=True,
        )
        df_eval = pd.DataFrame(
            [
                {
                    "Menu": c["nama_menu"],
                    "Hari": c["hari"],
                    "Shift": c["shift"],
                    "Cuaca": c["cuaca"],
                    "Promo": "Ya" if int(c["ada_promo"]) else "Tidak",
                    "Aktual (porsi)": int(c["aktual"]),
                    "Prediksi (porsi)": float(c["prediksi"]),
                    "Selisih (porsi)": float(c["selisih"]),
                }
                for c in contoh
            ]
        )
        st.dataframe(
            df_eval,
            hide_index=True,
            width="stretch",
            column_config={
                "Aktual (porsi)": st.column_config.NumberColumn(format="%d"),
                "Prediksi (porsi)": st.column_config.NumberColumn(format="%.2f"),
                "Selisih (porsi)": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    with st.container(border=True, key="kartu_eval_grafik"):
        st.markdown(
            '<h3 class="card-title">Grafik aktual vs prediksi</h3>'
            '<p class="card-desc">Batang gelap menunjukkan penjualan aktual, batang merah menunjukkan hasil prediksi model.</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            grafik_contoh_evaluasi(contoh),
            use_container_width=True,
            theme=None,
            config={"displayModeBar": False},
            key="grafik_evaluasi_model",
        )


# ---------------------------------------------------------------------------
# Titik masuk aplikasi
# ---------------------------------------------------------------------------
def main() -> None:
    """Mengatur konfigurasi halaman, memuat CSS, dan merutekan pengguna sesuai peran."""
    st.set_page_config(
        page_title="McDonald's | Prediksi Produksi & Sisa Makanan",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.html(f"<style>{CSS}</style>")

    try:
        siapkan_basis_data()
    except Exception as exc:  # Tampilkan pesan yang bisa ditindaklanjuti
        st.error(
            f"Basis data tidak dapat disiapkan: {exc}. "
            "Jalankan 'python db/seed_data.py' dari terminal lalu muat ulang halaman."
        )
        return

    pengguna = st.session_state.get("user")
    if not pengguna:
        # Halaman login berdiri sendiri tanpa sidebar; sembunyikan sidebar bawaan Streamlit.
        st.html(
            "<style>[data-testid=\"stSidebar\"], [data-testid=\"stHeader\"], "
            "[data-testid=\"stSidebarCollapsedControl\"], [data-testid=\"collapsedControl\"], "
            "[data-testid=\"stSidebarResizer\"] { display: none !important; }</style>"
        )
        render_login()
        return
    render_sidebar(pengguna)
    if pengguna["role"] == "staf":
        render_halaman_staf(pengguna)
    elif pengguna["role"] == "manajer":
        render_halaman_manajer(pengguna)
    else:
        st.session_state.clear()
        st.rerun()


if __name__ == "__main__":
    main()
