"""
app.py — Aplikasi Web Streamlit Digital Audio Equalizer 3-Band (PK-3)
======================================================================
Dapat dijalankan dengan salah satu perintah:
    streamlit run app.py
atau langsung:
    python app.py

Mengintegrasikan:
  - PK-1 (`pk1_preprocessing.py`): ingest audio (.wav/.mp3/.aac), resampling 48 kHz,
    normalisasi 0.95, & DC Blocker IIR Butterworth orde 4.
  - PK-2 (`pk2_filterbank.py`): filter bank FIR Kaiser (2.067 tap) vs IIR Butterworth
    (145 SOS) + analisis kuantisasi koefisien 64-bit vs 32-bit vs 16-bit & pole-zero.
  - PK-3 (`pk3_engine.py`, `pk3_server.py`): pemrosesan kausal per blok 1.024 sampel,
    spektrum live mengikuti putaran audio, metrik latensi per blok secara live,
    dan ekspor WAV (16-bit / 24-bit / Float64).
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit import runtime as st_runtime

# Jika dijalankan langsung dengan `python app.py`, otomatis jalankan `streamlit run app.py`
if __name__ == "__main__" and not st_runtime.exists():
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    raise SystemExit(stcli.main())

import streamlit as st

from pk2_filterbank import PK2FilterBank
from pk3_server import start_dsp_server

ROOT_DIR = Path(__file__).resolve().parent
UI_PATH = ROOT_DIR / "frontend" / "ui.html"

st.set_page_config(
    page_title="Digital Audio Equalizer 3-Band · FIR vs IIR",
    page_icon="🎛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Hilangkan padding/chrome default Streamlit agar antarmuka menyatu mulus
st.markdown(
    """
    <style>
      header[data-testid="stHeader"] { display: none; }
      #MainMenu, footer { visibility: hidden; }
      .stApp {
        background: linear-gradient(180deg, #08407f 0%, #12306a 42%, #222657 100%);
      }
      .block-container {
        padding: 0 !important;
        max-width: 100% !important;
      }
      div[data-testid="stIFrame"] iframe {
        border: 0 !important;
        display: block;
        min-height: 2280px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def init_backend():
    fb = PK2FilterBank()
    fb.get_quantization_report()  # prekomputasi tabel/grafik PK-2 sekali di awal
    server, port, _ = start_dsp_server(ROOT_DIR, fb)
    return server, port


with st.spinner("Menyiapkan filter bank PK-2 & mesin DSP Python…"):
    _, api_port = init_backend()

html_src = UI_PATH.read_text(encoding="utf-8").replace("__API_BASE__", f"http://127.0.0.1:{api_port}")

st.iframe(html_src, width="stretch", height="content", alt="Digital Audio Equalizer 3-Band FIR vs IIR")
