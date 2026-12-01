# equalizer-3band
Web-based 3-band audio equalizer (**Low**, **Mid**, **High**) untuk membandingkan performa filter digital **FIR** vs **IIR**.

## Arsitektur Pipeline PK-1

`pk1_preprocessing.py` beroperasi secara *in-memory* (`float64` NumPy array), dapat langsung di-`import` ke *backend* tanpa I/O file perantara.

```text
[Input Audio (.wav / .mp3 / .aac / .m4a / BytesIO)]
       │
       ▼  load_and_preprocess_audio()
[Decode ──► Mono ──► Resample 48 kHz ──► Peak Norm (0.95)]
       │
       ▼  design_dc_blocker() + process_dc_blocker_blockwise()
[DC Blocker: IIR Butterworth HPF Orde 4 (2 SOS, fc = 20 Hz), N = 1024]
       │
       ├──────────────────────────────────────────┐
       ▼ (Backend PK-3)                           ▼ (Validasi PK-1)
[Clean Signal (float64) in RAM]            [analyze_and_plot_signal()]
       │                                          │
       ▼                                          ▼
[Filter Bank Low / Mid / High]             [Export .wav & FFT .png]
```


## API Reference (pk1_preprocessing.py)
`SYSTEM_SPECS (dict)`

- Konstanta baseline parameter sistem (sampling rate, block size, spesifikasi DC blocker, crossover band, dan toleransi riak/atenuasi).

`load_and_preprocess_audio(file_input, target_fs=48000, normalize=True) -> tuple[np.ndarray, int]`

- Mendukung file path (str) maupun objek in-memory (BytesIO / Streamlit UploadedFile).
- Konversi ke mono float64, resampling ke 48 kHz, dan peak normalization ke 0.95 (-0.45 dBFS) sebagai headroom.

`design_dc_blocker(fs=48000, fc=20.0, order=4) -> np.ndarray`
- Mengembalikan matriks koefisien Second-Order Sections (sos, shape (2, 6)) untuk IIR Butterworth HPF.

`process_dc_blocker_blockwise(audio_signal, sos, block_size=1024) -> np.ndarray`
- Pemrosesan kausal per blok (N = 1024) dengan mempertahankan filter state (zi -> zf) antarblok via scipy.signal.sosfilt.

`analyze_and_plot_signal(raw_sig, clean_sig, fs, title_prefix, save_fig_path) -> dict`
- Ekstraksi metrik sinyal (durasi, jumlah blok, DC offset, RMS dBFS) dan ekspor plot waveform + spektrum FFT (Hanning window).

## Spesifikasi

| Parameter  | Nilai  | Keterangan Teknis |
| :--- | :--- | :--- |
| **Sampling rate ($f_s$)** | `48.000 Hz` | *Nyquist* = 24 kHz |
| **Format Internal** | `Mono, float64` | Presisi ganda untuk stabilitas filter IIR |
| **Format Ekspor Dataset Uji** | `WAV, 16-bit PCM` | Uncompressed |
| **Blok Streaming ($N$)** | `1024 sampel` | Durasi frame 21,33 ms per blok |
| **DC Blocker** | `IIR Butterworth Orde 4` | 2 SOS, $f_{\text{stop}} = 5\text{ Hz}$, $f_{\text{pass}} = 20\text{ Hz}$ |
| **Low-Band (LPF)** | $f_{\text{pass}} = 220\text{ Hz}$, $f_{\text{stop}} = 280\text{ Hz}$ | $f_c = 250\text{ Hz}$ |
| **Mid-Band (BPF)** | $f_{\text{pass}} = 280 - 3800\text{ Hz}$ | $f_{\text{stop1}} = 220\text{ Hz}$, $f_{\text{stop2}} = 4200\text{ Hz}$ |
| **High-Band (HPF)** | $f_{\text{stop}} = 3800\text{ Hz}$, $f_{\text{pass}} = 4200\text{ Hz}$ |  $f_c = 4\text{ kHz}$ |
| **Passband Ripple($R_p$)** | $\le 1\text{ dB}$ | Toleransi desain filter FIR & IIR |
| **Stopband Attenuation ($A_s$)** | $\ge 40\text{ dB}$ | Toleransi DC Blocker & filter 3-band |

## Stuktur Repo

```
equalizer-3band/
├── requirements.txt
├── README.md
├── pk1_preprocessing.py        # Modul PK-1
└── output_pk1/                 # Dataset uji & plot spektrum awal
    ├── Klip_1_Ucapan_clean.wav
    ├── Klip_1_Ucapan_analisis_awal.png
    ├── Klip_2_Musik_clean.wav
    └── Klip_2_Musik_analisis_awal.png
```

## Quick Start

### PK-2 (Akses spesifikasi & Dataset Uji)
```
import soundfile as sf
from pk1_preprocessing import SYSTEM_SPECS

fs = SYSTEM_SPECS["fs"]
block_size = SYSTEM_SPECS["block_size"]
bands = SYSTEM_SPECS["bands"]

sinyal_uji, _ = sf.read("output_pk1/Klip_1_Ucapan_clean.wav")
```

### PK-3 (Integrasi Pipeline Backend)
```
from pk1_preprocessing import (
    SYSTEM_SPECS,
    load_and_preprocess_audio,
    design_dc_blocker,
    process_dc_blocker_blockwise
)

def preprocess_pipeline(uploaded_file):
    raw_sig, fs = load_and_preprocess_audio(uploaded_file, target_fs=SYSTEM_SPECS["fs"])
    sos_dc = design_dc_blocker(fs=fs, fc=SYSTEM_SPECS["dc_blocker"]["f_pass"])
    clean_sig = process_dc_blocker_blockwise(raw_sig, sos_dc, block_size=SYSTEM_SPECS["block_size"])
    return clean_sig, fs
```

## Dataset Uji & Hasil Baseline PK-1

Dataset uji terstandar disimpan di direktori `output_pk1/` dalam format **WAV 48 kHz, Mono, 16-bit PCM**:

1. **Klip 1 — Ucapan (`Klip_1_Ucapan_clean.wav`):**
   * **Sumber:** Direkam enggunakan laptop, kalimat dari Harvard Sentences (IEEE Recommended Practice for Speech Quality Measurements).
   * **Distribusi Energi:** Low (`22.2%`), Mid (`74.6%`), High (`3.1%`)
2. **Klip 2 — Musik Instrumen (`Klip_2_Musik_clean.wav`):**
   * **Sumber:** Musik instrumen **Freesound**.
   * **Distribusi Energi:** Low (`76.6%`), Mid (`14.1%`), High (`9.3%`)

#### Metrik Kuantitatif Hasil Pra-Pemrosesan

| Metrik | Klip 1 (Ucapan) | Klip 2 (Musik) |
| :--- | :--- | :--- |
| **Durasi** | `29.02 detik` | `17.78 detik` |
| **Jumlah Sampel (`48 kHz`)** | `1.392.751 sampel` | `853.335 sampel` |
| **Jumlah Blok ($N = 1024$)** | `1.361 blok` | `834 blok` |
| **DC Offset Awal** | `-0.000002` | `-0.000172` |
| **DC Offset Akhir (Pasca-HPF 20 Hz)** | `-0.000002` | `-0.000024` |
| **Level RMS** | `-21.71 dBFS` | `-12.56 dBFS` |

### Koefisien SOS DC Blocker (IIR Butterworth Orde 4, $f_c = 20\text{ Hz}$)
Matriks koefisien *Second-Order Sections* (`2 x 6`) yang dihasilkan `design_dc_blocker()` pada $f_s = 48\text{ kHz}$:

```python
[[ 0.99658527, -1.99317054,  0.99658527,  1.        , -1.99516742,  0.99517426],
 [ 1.        , -2.        ,  1.        ,  1.        , -1.99799143,  0.99799828]]
 ```