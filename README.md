# equalizer-3band

Aplikasi web interaktif **Digital Audio Equalizer 3-Band** (**Low**, **Mid**, **High**) berbasis **Python + Streamlit** untuk membandingkan kinerja filter **FIR (Kaiser Window)** vs **IIR (Butterworth SOS)** secara waktu-nyata per blok (`1.024` sampel) beserta analisis dampak kuantisasi koefisien **64-bit (`Float64`) vs 32-bit (`Float32`) vs 16-bit (`Float16`)**.

Proyek Akhir Mata Kuliah **Teknik Pemrosesan Sinyal Lanjut (TKE2203)** — Program Studi Magister Teknik Elektro, Universitas Jember.

---

## Daftar Isi
1. [Spesifikasi Sistem](#spesifikasi-sistem)
2. [Instalasi & Cara Menjalankan Website](#instalasi--cara-menjalankan-website)
3. [Tutorial Tampilan Website](#tutorial-tampilan-website)
4. [Cara Penggunaan (Langkah demi Langkah)](#cara-penggunaan-langkah-demi-langkah)
5. [Struktur Repositori](#struktur-repositori)
6. [Integrasi Modul (PK-1, PK-2, PK-3)](#integrasi-modul-pk-1-pk-2-pk-3)
7. [Baseline PK-1 & Dataset Uji](#baseline-pk-1--dataset-uji)

---

## Spesifikasi Sistem

| Parameter | Nilai | Catatan |
| :--- | :--- | :--- |
| **Sampling Rate ($f_s$)** | `48000 Hz` | Nyquist = `24000 Hz` |
| **Internal Format** | `Mono, float64` | Presisi ganda untuk stabilitas biquad IIR |
| **Block Size ($N$)** | `1024 samples` | Durasi frame `21,33 ms` |
| **DC Blocker (PK-1)** | `IIR Butterworth Order 4` | 2 SOS, $f_{\text{stop}} = 5\text{ Hz}$, $f_{\text{pass}} = 20\text{ Hz}$ ($f_{-3\text{dB}} = 16,89\text{ Hz}$) |
| **Low-Band (LPF)** | $f_{\text{pass}} = 220\text{ Hz}$, $f_{\text{stop}} = 280\text{ Hz}$ | $f_c = 250\text{ Hz}$ · FIR `2.067` tap / IIR orde `41` (`21 SOS`) |
| **Mid-Band (BPF)** | $f_{\text{pass}} = 280 - 3800\text{ Hz}$ | $f_{\text{stop1}} = 220\text{ Hz}$, $f_{\text{stop2}} = 4200\text{ Hz}$ · FIR `2.067` tap / IIR orde `162` (`81 SOS`) |
| **High-Band (HPF)** | $f_{\text{stop}} = 3800\text{ Hz}$, $f_{\text{pass}} = 4200\text{ Hz}$ | $f_c = 4000\text{ Hz}$ · FIR `2.067` tap / IIR orde `86` (`43 SOS`) |
| **Passband Ripple ($R_p$)** | $\le 1\text{ dB}$ | Toleransi desain filter |
| **Stopband Attenuation ($A_s$)** | $\ge 40\text{ dB}$ | Toleransi desain filter |
| **Target Latensi Algoritmik** | $\le 50\text{ ms}$ | Buffering blok + *group delay* + komputasi per blok Python |

---

## Instalasi & Cara Menjalankan Website

### 1. Prasyarat
- **Python 3.10+** (direkomendasikan Python 3.12)
- Koneksi/dependensi Python pada `requirements.txt`

### 2. Instalasi Dependensi
```bash
pip install -r requirements.txt
```
> Paket utama yang dipasang: `streamlit`, `numpy`, `scipy`, `soundfile`, `imageio-ffmpeg` (untuk dekode `.mp3`/`.aac`/`.m4a` tanpa FFmpeg eksternal), `matplotlib`, dan `pandas`.

### 3. Menjalankan Aplikasi Web
Di direktori utama proyek, jalankan salah satu perintah berikut:
```bash
streamlit run app.py
```
atau langsung:
```bash
python app.py
```
Browser akan otomatis membuka `http://localhost:8501`. *(Saat pertama kali dibuka, backend membutuhkan ~3–4 detik untuk merancang filter bank PK-2 dan menghitung tabel kuantisasi sebelum antarmuka muncul.)*

### 4. Menjalankan Uji Integrasi (Opsional)
Untuk memverifikasi desain filter PK-2, kesinambungan pemrosesan blok PK-3, dekode audio, dan endpoint server lokal:
```bash
python tests/test_pk_integration.py
```

---

## Tutorial Tampilan Website

Antarmuka dibagi menjadi **3 area utama** dari atas ke bawah:

### 1. Bilah Kontrol Atas (*Topbar*) & Pengalih Presisi
- **`Unggah audio`**: Mengunggah berkas audio sendiri (`.wav`, `.mp3`, `.aac`, `.m4a`, `.ogg`, `.flac`). Anda juga bisa langsung **menyeret & menjatuhkan (*drag & drop*)** file audio ke jendela browser.
- **`Sinyal demo`**: Memuat sinyal uji sintetis 16 detik berisi komponen *kick* (`55 Hz`), *bass* (`110 Hz`), melodi *mid*, dan *hi-hat*.
- **`Dataset PK-1…`**: Menu *dropdown* untuk memuat langsung klip uji standar dari folder `dataset/` maupun `evaluation/noisy_inputs/` (`harvard_01`, `harvard_02`, `harvard_03`, `harvard_04`, `musik`, `musik_02`).
- **Label Status Berkas & Chip Spesifikasi**: Menampilkan nama audio aktif, durasi, metode dekoder PK-1, serta parameter sistem (`fs = 48 kHz`, `Blok = 1024 sampel`, `DC blocker`, dan batas pita `250 Hz` & `4 kHz`).
- **Presisi Koefisien (PK-2)**: Pilihan **`64-bit (Float64)`**, **`32-bit (Float32)`**, atau **`16-bit (Float16)`** untuk mengganti presisi koefisien filter kedua equalizer secara langsung, serta tombol **`Analisis Kuantisasi 16-bit vs 64-bit ↓`** untuk menggulir ke bagian evaluasi di bawah.

### 2. Dua Halaman Equalizer Berdampingan (Kiri: `FIR`, Kanan: `IIR`)
Kedua panel memiliki tata letak simetris untuk memudahkan perbandingan langsung (*A/B testing*):

- **Header Panel & Tombol `Reset`**:
  - Kiri menampilkan **`FIR`** (*Kaiser Window*, $\beta = 3,9754$, $M = 2.066$ / `2.067` tap, fase linear, metode *overlap-save* FFT).
  - Kanan menampilkan **`IIR`** (*Butterworth SOS*, Low orde `41`, Mid orde `162`, High orde `86`, total `145` *biquad section*).
  - Tombol **`Reset`** mengembalikan ketiga slider panel tersebut ke `0,0 dB`.
- **Panel Waveform Hijau**:
  - Menampilkan bentuk gelombang audio setelah pra-pemrosesan PK-1 dengan penanda waktu (*playhead* putih).
  - Posisi putar dibagi bersama antara panel FIR dan IIR: menggeser atau mengeklik titik mana pun di salah satu *waveform* memindahkan posisi putar keduanya.
- **Kartu Equalizer 3-Band**:
  - **Tab Preset**: 10 pilihan preset cepat (`Default`, `Full bass`, `Full treble`, `Full bass treble`, `Vocal`, `Laptop speakers`, `Party`, `Pop`, `Rock`, `Reggae`).
  - **3 Slider Vertikal (`Low`, `Mid`, `High`)**: Rentang **`−12,0 dB`** sampai **`+12,0 dB`** (kenaikan `0,5 dB`). *Double-click* pada slider untuk mengembalikan ke `0,0 dB`, atau gunakan tombol panah keyboard saat slider fokus.
  - **Grafik `Spektrum` (`sebelum` vs `sesudah`)**: Memperlihatkan spektrum FFT 2048-titik secara *live* mengikuti suara yang sedang berputar (abu-abu = input bersih PK-1, biru/oranye = keluaran terfilter), lengkap dengan garis vertikal penanda frekuensi dominan aktif (`f_dom`) dan nomor blok saat ini.
  - **Grafik `Respons filter (dB)`**: Menampilkan kurva magnitudo gabungan `20 Hz – 20 kHz` dari ketiga slider. Saat mode `32-bit` atau `16-bit` aktif, garis putus-putus **`64-bit ref`** ikut ditampilkan agar penyimpangan kuantisasi langsung terlihat.
- **5 Kartu Metrik Kinerja & Latensi (Live Per Blok)**:
  - **`Buffering blok`**: Durasi frame `21,33 ms` (`1024 sampel @ 48 kHz`) beserta penghitung `blok #k / total` selama pemutaran.
  - **`Group delay`**: Pada **FIR** bernilai konstan **`21,52 ms`** (`M/2 = 1.033` sampel); pada **IIR** dihitung *live* sebagai rata-rata berbobot daya spektrum aktif blok yang sedang dilewati (beserta `f_dom` aktif dan rentang min–maks).
  - **`Komputasi / blok`**: Waktu eksekusi CPU Python per blok `1.024` sampel (diukur nyata dengan `time.perf_counter()`), disertai rata-rata dan nilai maksimumnya.
  - **`Latensi total`**: Penjumlahan *live* `Buffering + Group delay + Komputasi` dengan status **`≤ 50 ms ✓`** (hijau) atau **`> 50 ms ✗`** (merah) serta persentase blok yang memenuhi batas `50 ms`.
  - **`Beban perkalian`**: Perbandingan teoretis perkalian per sampel (`6.201` pada FIR direct form vs `725` pada IIR SOS — hemat `88,31%`).
- **Baris Bawah Pemutar & Unduh**:
  - **Tombol Play / Pause** (`▶` / `❚❚`, atau tekan `Space`) untuk mendengarkan hasil masing-masing arsitektur filter.
  - **Pemilih Format WAV** (`WAV 16-bit`, `WAV 24-bit`, atau `WAV Float64`) dan tombol putih **`Save`** untuk mengunduh hasil pemrosesan Python.

### 3. Bagian Analisis Kuantisasi `16-bit` vs `64-bit` & Pole-Zero (PK-2)
Berada tepat di bawah kedua panel equalizer:
- **Bar Ringkasan PK-1**: Menampilkan durasi, total blok `1.024` sampel, penurunan `DC Offset` sebelum/sesudah DC Blocker, `RMS (dBFS)`, dan persentase energi `Low / Mid / High` dari audio yang sedang dimuat.
- **Panel Dinamis: Dampak Kuantisasi `16-bit` vs `64-bit` pada Audio yang Diunggah**:
  - Menghitung ulang secara otomatis tiap kali lagu diganti atau slider digeser:
  - **Tabel Metrik Audio Aktif**: Menampilkan **SQNR (`64 vs 16-bit`)**, **Galat Maks**, **Peak (`64→16`)**, **RMS dBFS (`64→16`)**, dan **% Klip > 1** untuk FIR maupun IIR.
  - **Spektrum Audio Aktif (Welch)**: Membandingkan spektrum lagu asli, `FIR 64/16-bit`, `IIR 64-bit`, dan `IIR 16-bit`.
  - **Profil Galat Kuantisasi per Blok + Indikator Live**: Grafik galat $|y_{64} - y_{16}|$ sepanjang durasi lagu dengan garis *playhead* putih bergerak dan pembacaan nilai galat `FIR` & `IIR` pada blok aktif.
- **Kartu Ringkasan, Peta Kutub Bidang-Z, Magnitudo Kuantisasi, & Tabel PK-2**:
  - **Peta Kutub Bidang-Z** untuk `Bass (21 SOS)`, `Mid (81 SOS)`, dan `Treble (43 SOS)` di sekitar lingkaran satuan $|z| = 1$ (`× Float64`, `+ Float32`, `○ Float16`).
  - **Kurva Respons Magnitudo IIR** per pita (`Float64` vs `Float32` vs `Float16`) dan **Rekonstruksi Unity Gain `0 dB`** ($H_B + H_M + H_T$).
  - **Tabel Kutub & Pergeseran Kutub ($\Delta p$)**, **Tabel Underflow Pembilang SOS** sebelum/sesudah redistribusi gain, serta **Tabel Evaluasi Ripple & Redaman** lengkap (`18` baris FIR & IIR).

---

## Cara Penggunaan (Langkah demi Langkah)

### Skenario 1 — Mengolah & Membandingkan Audio Sendiri (FIR vs IIR)
1. Klik **`Unggah audio`** (atau seret file `.wav` / `.mp3` / `.aac`) di bilah atas. Tunggu beberapa saat hingga PK-1 selesai mendekode ke `48 kHz` dan menampilkan *waveform* hijau.
2. Pada panel **FIR** (kiri) atau **IIR** (kanan), pilih salah satu preset (misalnya **`Vocal`** untuk memperjelas rekaman ucapan kelas dan meredam dengung rendah) atau atur manual 3 slider **Low**, **Mid**, **High**.
3. Tekan tombol **Play (`▶`)** di panel **FIR**, amati pergerakan spektrum *before–after*, nilai `Group delay` konstan `21,52 ms`, serta `Latensi total`.
4. Klik posisi waktu yang sama pada *waveform* atau langsung tekan **Play (`▶`)** di panel **IIR** (panel FIR otomatis dijeda). Bandingkan suara, kurva *crossover* di `250 Hz` & `4 kHz`, waktu komputasi per blok, dan `Group delay` yang berubah dinamis mengikuti frekuensi dominan audio.

### Skenario 2 — Menguji Dampak Kuantisasi 16-bit vs 64-bit
1. Muat lagu yang kaya frekuensi rendah (contoh di menu **`Dataset PK-1…`**: **`[dev] musik.wav`**) lalu putar pada panel **IIR** dalam mode **`64-bit (Float64)`**.
2. Klik **`16-bit (Float16)`** pada bilah atas (atau tombol **`Uji 16-bit`** di bagian bawah):
   - Amati grafik **`Respons filter (dB)`** di panel IIR: kurva `Float16` melonjak hingga `~+17 dB` pada frekuensi rendah dibanding garis putus-putus `64-bit ref`.
   - Dengarkan perbedaan suaranya (bass menjadi berlebihan/distorsi) dan amati status **Peak & % Klip**.
   - Gulir ke bagian **Analisis Kuantisasi** untuk membandingkan langsung **SQNR IIR vs FIR**, lonjakan spektrum Welch `IIR 16-bit`, dan pergeseran kutub di Bidang-Z (tetap $|p| < 1$ namun merusak magnitudo).
3. Bandingkan dengan memuat klip ucapan (`[dev] harvard_03.wav`) untuk melihat bahwa besarnya degradasi `Float16` pada sinyal nyata bergantung pada seberapa banyak energi lagu di pita Low.

### Skenario 3 — Mengunduh Hasil Audio
1. Pilih format keluaran di kanan bawah panel yang diinginkan (**`WAV 16-bit`**, **`WAV 24-bit`**, atau **`WAV Float64`**).
2. Klik tombol putih **`Save`** pada panel **FIR** atau **IIR** untuk mengunduh berkas `.wav` hasil pemrosesan blok Python.

---

## Struktur Repositori

```text
equalizer-3band/
├── app.py                        # Entry point Streamlit & host aplikasi web
├── pk1_preprocessing.py          # PK-1: decode, resample 48 kHz, DC Blocker & generator noisy
├── pk2_filterbank.py             # PK-2: desain FIR Kaiser & IIR SOS + analisis kuantisasi 64/32/16-bit
├── pk3_engine.py                 # PK-3: mesin blok 1024 sampel, live GD, timing, SQNR lagu & ekspor WAV
├── pk3_server.py                 # PK-3: server API lokal HTTP + payload biner untuk Streamlit
├── requirements.txt              # Daftar dependensi Python
├── README.md                     # Dokumentasi & tutorial penggunaan
├── .streamlit/
│   └── config.toml               # Konfigurasi tema & server Streamlit (headless = false)
├── frontend/
│   └── ui.html                   # Antarmuka web dual-panel FIR vs IIR + Web Audio & Canvas 60 fps
├── tests/
│   └── test_pk_integration.py    # Uji otomatis integrasi PK-1, PK-2, PK-3, & server API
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

---

## Integrasi Modul (PK-1, PK-2, PK-3)

### PK-1 — Pipeline Praproses (`pk1_preprocessing.py`)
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

### PK-2 — Filter Bank & Kuantisasi (`pk2_filterbank.py`)
```python
from pk2_filterbank import PK2FilterBank

fb = PK2FilterBank(fs=48000, block_size=1024)
report = fb.get_quantization_report()  # Tabel kutub, underflow SOS, ripple/redaman Float64/32/16
```

### PK-3 — Pemrosesan Blok Kausal (`pk3_engine.py`)
```python
from pk3_engine import make_demo_source, process_eq_blocks, export_wav_bytes

src = make_demo_source()
res_fir = process_eq_blocks(src, fb, mode="fir", gains_db=(3.0, 0.0, -3.0), precision="float64")
res_iir = process_eq_blocks(src, fb, mode="iir", gains_db=(3.0, 0.0, -3.0), precision="float64")
wav_bytes, ext = export_wav_bytes(res_fir["y_out"], fmt="pcm16")
```

### Evaluasi SNR Offline (`evaluation/run_metrics.py`)
Simpan output pemfilteran ke `evaluation/eq_outputs/fir/<label>_fir.wav` dan `evaluation/eq_outputs/iir/<label>_iir.wav`, lalu jalankan:
```bash
python evaluation/run_metrics.py
```
untuk memperbarui `evaluation/results/hasil_snr.csv` dan plot spektrum.

---

## Baseline PK-1 & Dataset Uji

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
