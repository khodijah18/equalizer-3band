# equalizer-3band

Web-based 3-band digital audio equalizer (**Low**, **Mid**, **High**) untuk komparasi performa filter **FIR** vs **IIR**.

## Spesifikasi Sistem

| Parameter | Nilai | Catatan |
| :--- | :--- | :--- |
| **Sampling Rate ($f_s$)** | `48000 Hz` | Nyquist = `24000 Hz` |
| **Internal Format** | `Mono, float64` | Presisi ganda untuk stabilitas biquad IIR |
| **Block Size ($N$)** | `1024 samples` | Frame `21.33 ms` |
| **DC Blocker** | `IIR Butterworth Order 4` | 2 SOS, $f_{\text{stop}} = 5\text{ Hz}$, $f_{\text{pass}} = 20\text{ Hz}$ ($f_{-3\text{dB}} = 16.89\text{ Hz}$) |
| **Low-Band (LPF)** | $f_{\text{pass}} = 220\text{ Hz}$, $f_{\text{stop}} = 280\text{ Hz}$ | $f_c = 250\text{ Hz}$ |
| **Mid-Band (BPF)** | $f_{\text{pass}} = 280 - 3800\text{ Hz}$ | $f_{\text{stop1}} = 220\text{ Hz}$, $f_{\text{stop2}} = 4200\text{ Hz}$ |
| **High-Band (HPF)** | $f_{\text{stop}} = 3800\text{ Hz}$, $f_{\text{pass}} = 4200\text{ Hz}$ | $f_c = 4000\text{ Hz}$ |
| **Passband Ripple ($R_p$)** | $\le 1\text{ dB}$ | Toleransi desain filter |
| **Stopband Attenuation ($A_s$)** | $\ge 40\text{ dB}$ | Toleransi desain filter |

## Struktur Repositori

```text
equalizer-3band/
├── requirements.txt
├── README.md
├── pk1_preprocessing.py          # Modul praproses & generator noisy_inputs (in-memory float64)
├── dataset/
│   ├── dev/                      # 2 klip kalibrasi gain EQ (ucapan + musik bass)
│   ├── test/                     # 3 klip uji objektif SNR (2 ucapan + musik treble)
│   └── real_record/              # 1 klip rekaman mikrofon nyata
└── evaluation/
    ├── run_metrics.py            # Kalkulator SNR & plot spektrum before-after EQ
    ├── preprocessed/             # Output bersih 48 kHz (*_clean.wav) & ringkasan_praproses_pk1.csv
    ├── noisy_inputs/             # Input terdegradasi (*_noisy.wav) untuk pengujian PK-2
    └── results/                  # hasil_snr.csv & grafik spektrum before-after EQ
```

## Integrasi Modul (`pk1_preprocessing.py`)

### PK-2 — Akses Spesifikasi, Dataset Uji & Evaluasi SNR
```python
import soundfile as sf
from pk1_preprocessing import SYSTEM_SPECS

fs = SYSTEM_SPECS["fs"]
block_size = SYSTEM_SPECS["block_size"]
bands = SYSTEM_SPECS["bands"]

# Contoh pembacaan input uji ΔSNR (dev & test) dan rekaman nyata (real_record)
sig_noisy, _ = sf.read("evaluation/noisy_inputs/harvard_03_noisy.wav", dtype="float64")
sig_real, _ = sf.read("evaluation/preprocessed/harvard_01_clean.wav", dtype="float64")
```
Simpan output pemfilteran ke `evaluation/eq_outputs/fir/<label>_fir.wav` dan `evaluation/eq_outputs/iir/<label>_iir.wav`, lalu jalankan `python evaluation/run_metrics.py` untuk memperbarui `hasil_snr.csv` dan plot spektrum.

### PK-3 — Pipeline Praproses Backend
```python
from pk1_preprocessing import (
    SYSTEM_SPECS,
    load_and_preprocess_audio,
    design_dc_blocker,
    process_dc_blocker_blockwise,
)

def preprocess_pipeline(file_input):
    raw_sig, fs = load_and_preprocess_audio(file_input, target_fs=SYSTEM_SPECS["fs"])
    dc = SYSTEM_SPECS["dc_blocker"]
    sos_dc = design_dc_blocker(fs=fs, f_pass=dc["f_pass"], f_stop=dc["f_stop"], rp=dc["rp"], as_=dc["as"])
    clean_sig = process_dc_blocker_blockwise(raw_sig, sos_dc, block_size=SYSTEM_SPECS["block_size"])
    return clean_sig, fs
```

## Baseline PK-1

### Dataset Terstandar (`48 kHz, Mono`) & Baseline SNR

| Split | Label | Deskripsi | Durasi | RMS | `SNR In` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dev` | `harvard_03` | Ucapan bersih (Harvard Sentences) | `30.01 s` | `-20.63 dBFS` | `9.34 dB` |
| `dev` | `musik` | Musik instrumen dominan bass (76.6% Low) | `17.78 s` | `-12.56 dBFS` | `9.08 dB` |
| `test` | `harvard_02` | Ucapan bersih (Harvard Sentences) | `30.01 s` | `-18.84 dBFS` | `7.77 dB` |
| `test` | `harvard_04` | Ucapan bersih (Harvard Sentences) | `30.01 s` | `-19.98 dBFS` | `7.95 dB` |
| `test` | `musik_02` | Musik instrumen dominan treble (55.2% High) | `18.00 s` | `-26.32 dBFS` | `1.24 dB` |
| `real_record` | `harvard_01` | Rekaman mikrofon laptop nyata | `29.02 s` | `-21.71 dBFS` | `N/A` |

Metrik lengkap tersedia di `evaluation/preprocessed/ringkasan_praproses_pk1.csv` dan `evaluation/results/hasil_snr.csv`.

### Matriks Koefisien SOS DC Blocker (`fs = 48000 Hz`)
Hasil `scipy.signal.buttord` ($f_{\text{pass}} = 20\text{ Hz}$, $f_{\text{stop}} = 5\text{ Hz}$, $R_p \le 1\text{ dB}$, $A_s \ge 40\text{ dB}$):
- **Orde:** `4` (`2 SOS`), $f_{-3\text{dB}} = 16.89\text{ Hz}$ | **Respons:** `-42.3 dB @ 5 Hz`, `-1.0 dB @ 20 Hz`

```python
[[ 0.99711518, -1.99423036,  0.99711518,  1.        , -1.99591781,  0.99592269],
 [ 1.        , -2.        ,  1.        ,  1.        , -1.99830422,  0.9983091 ]]
```