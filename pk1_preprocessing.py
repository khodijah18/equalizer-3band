import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import soundfile as sf

try:
    import librosa
except ImportError:
    librosa = None

ROOT_DIR = Path(__file__).resolve().parent
SUPPORTED_EXTS = {".wav", ".mp3", ".aac", ".m4a", ".flac", ".ogg"}

# 1. SPESIFIKASI SISTEM & PROFIL DEGRADASI

SYSTEM_SPECS = {
    "fs": 48000,
    "block_size": 1024,
    "dc_blocker": {
        "f_pass": 20.0,
        "f_stop": 5.0,
        "rp": 1.0,
        "as": 40.0,
    },
    "bands": {
        "low": {"f_pass": 220.0, "f_stop": 280.0, "fc": 250.0},
        "mid": {"f_stop1": 220.0, "f_pass1": 280.0, "f_pass2": 3800.0, "f_stop2": 4200.0},
        "high": {"f_stop": 3800.0, "f_pass": 4200.0, "fc": 4000.0},
    },
    "tolerances": {"rp": 1.0, "as": 40.0},
}

# Profil degradasi untuk pengujian EQ: (sub_bass_boost_db, treble_cut_db, rumble_snr_db)
DEGRADE_PROFILES = {
    "dev": (4.0, -14.0, 12.0),
    "test": (6.0, -18.0, 9.0),
}

# 2. DISCOVERY & PEMUATAN AUDIO (FILE / IN-MEMORY)

def discover_dataset_files(dataset_dir=None, splits=("dev", "test", "real_record")):
    """Memindai file audio di subfolder dataset secara terurut."""
    base_dir = Path(dataset_dir) if dataset_dir else ROOT_DIR / "dataset"
    files = []
    for split in splits:
        split_dir = base_dir / split
        if not split_dir.exists():
            continue
        for p in sorted(split_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                files.append({"split": split, "label": p.stem, "path": p})
    return files

def load_and_preprocess_audio(file_input, target_fs=48000, normalize=True):
    """
    Memuat audio dari path atau BytesIO/UploadedFile, konversi ke mono float64,
    resampling ke target_fs (48 kHz), dan peak normalization ke 0.95 (-0.45 dBFS).
    """
    try:
        if hasattr(file_input, "seek"):
            file_input.seek(0)
        sig, orig_fs = sf.read(file_input, dtype="float64", always_2d=False)
        if sig.ndim > 1:
            sig = np.mean(sig, axis=1)
        if orig_fs != target_fs:
            if librosa is not None:
                sig = librosa.resample(sig, orig_sr=orig_fs, target_sr=target_fs).astype(np.float64)
            else:
                gcd = np.gcd(int(orig_fs), int(target_fs))
                sig = signal.resample_poly(sig, target_fs // gcd, orig_fs // gcd).astype(np.float64)
    except Exception:
        if librosa is None:
            raise RuntimeError("Format non-WAV membutuhkan library 'librosa' dan 'ffmpeg'.")
        if hasattr(file_input, "seek"):
            file_input.seek(0)
        sig, _ = librosa.load(file_input, sr=target_fs, mono=True)
        sig = np.asarray(sig, dtype=np.float64)

    if normalize:
        peak = np.max(np.abs(sig))
        if peak > 1e-12:
            sig = sig * (0.95 / peak)

    return sig, int(target_fs)

# 3. DESAIN & PEMROSESAN DC BLOCKER (IIR BUTTERWORTH SOS)

def design_dc_blocker(fs=48000, f_pass=20.0, f_stop=5.0, rp=1.0, as_=40.0, return_info=False):
    """
    Merancang High-Pass IIR Butterworth via buttord dan mengembalikan koefisien SOS (float64).
    """
    nyq = 0.5 * fs
    order, wn = signal.buttord(f_pass / nyq, f_stop / nyq, rp, as_)
    sos = signal.butter(order, wn, btype="highpass", output="sos").astype(np.float64)

    if not return_info:
        return sos

    w, h = signal.sosfreqz(sos, worN=[f_stop, f_pass], fs=fs)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    info = {
        "order": int(order),
        "n_sos": int(sos.shape[0]),
        "f_3db_hz": round(float(wn * nyq), 2),
        "gain_stop_db": round(float(mag_db[0]), 1),
        "gain_pass_db": round(float(mag_db[1]), 1),
    }
    return sos, info

def process_dc_blocker_blockwise(audio_signal, sos, block_size=1024):
    """Pemrosesan kausal per blok dengan mempertahankan state filter (zi) antarblok."""
    sig = np.asarray(audio_signal, dtype=np.float64)
    out = np.empty_like(sig)
    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)

    for start in range(0, len(sig), block_size):
        end = min(start + block_size, len(sig))
        out[start:end], zi = signal.sosfilt(sos, sig[start:end], zi=zi)

    return out

# 4. GENERATOR SINYAL UJI TERDEGRADASI (NOISY INPUTS)

def degrade_audio(clean, fs, low_db, high_db, rumble_snr_db, seed=42):
    """
    Membentuk sinyal uji terdegradasi:
    1) Sub-bass boost (<150 Hz) + treble cut (>2000 Hz) zero-phase, pita vokal 150-2000 Hz tetap 0 dB.
    2) Low-frequency rumble (<180 Hz) deterministik.
    """
    lp_bass = signal.butter(4, 150.0, btype="lowpass", fs=fs, output="sos")
    hp_treble = signal.butter(4, 2000.0, btype="highpass", fs=fs, output="sos")
    muffled = (
        clean
        + (10.0 ** (low_db / 20.0) - 1.0) * signal.sosfiltfilt(lp_bass, clean)
        + (10.0 ** (high_db / 20.0) - 1.0) * signal.sosfiltfilt(hp_treble, clean)
    )

    rng = np.random.default_rng(seed)
    sos_rumble = signal.butter(4, 180.0, btype="lowpass", fs=fs, output="sos")
    rumble = signal.sosfilt(sos_rumble, rng.standard_normal(len(clean)))

    p_clean = np.mean(clean ** 2)
    rumble *= np.sqrt((p_clean / (10.0 ** (rumble_snr_db / 10.0))) / (np.mean(rumble ** 2) + 1e-12))

    degraded = muffled + rumble
    peak = np.max(np.abs(degraded))
    return degraded * (0.99 / peak) if peak > 0.99 else degraded

# 5. ANALISIS & PLOT SPEKTRUM AWAL

def analyze_and_plot_signal(raw_sig, clean_sig, fs, title_prefix="", save_fig_path=None):
    """Menghitung metrik sinyal praproses dan menyimpan plot waveform + spektrum FFT."""
    n = len(clean_sig)
    block_size = SYSTEM_SPECS["block_size"]
    rms_val = np.sqrt(np.mean(clean_sig ** 2))
    rms_dbfs = 20.0 * np.log10(max(rms_val, 1e-12))

    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    mag = np.abs(np.fft.rfft(clean_sig * np.hanning(n)))
    power = mag ** 2
    total_power = np.sum(power[freqs >= 20.0]) + 1e-12

    e_low = np.sum(power[(freqs >= 20.0) & (freqs < 250.0)]) / total_power * 100.0
    e_mid = np.sum(power[(freqs >= 250.0) & (freqs <= 4000.0)]) / total_power * 100.0
    e_high = np.sum(power[freqs > 4000.0]) / total_power * 100.0

    metrics = {
        "durasi_s": round(n / fs, 2),
        "jumlah_sampel": int(n),
        "jumlah_blok": int(np.ceil(n / block_size)),
        "dc_offset_awal": round(float(np.mean(raw_sig)), 6),
        "dc_offset_akhir": round(float(np.mean(clean_sig)), 6),
        "rms_dbfs": round(float(rms_dbfs), 2),
        "energi_low_pct": round(float(e_low), 1),
        "energi_mid_pct": round(float(e_mid), 1),
        "energi_high_pct": round(float(e_high), 1),
    }

    if save_fig_path is not None:
        fig, axes = plt.subplots(2, 1, figsize=(9, 5.5))
        t = np.arange(n) / fs
        axes[0].plot(t, clean_sig, color="#1f77b4", linewidth=0.5)
        axes[0].set_title(f"Waveform Praproses — {title_prefix}")
        axes[0].set_xlabel("Waktu (detik)")
        axes[0].set_ylabel("Amplitudo")
        axes[0].set_ylim([-1.05, 1.05])
        axes[0].grid(True, alpha=0.3)

        mag_db = 20.0 * np.log10(mag[1:] / (n / 2.0) + 1e-12)
        axes[1].semilogx(freqs[1:], mag_db, color="#2ca02c", linewidth=0.8)
        axes[1].axvline(20, color="red", linestyle="--", linewidth=0.9, label="DC Blocker (20 Hz)")
        axes[1].axvline(250, color="orange", linestyle=":", linewidth=0.9, label="Crossover 250 Hz")
        axes[1].axvline(4000, color="purple", linestyle=":", linewidth=0.9, label="Crossover 4 kHz")
        axes[1].set_title(f"Spektrum FFT (Hanning) — {title_prefix}")
        axes[1].set_xlabel("Frekuensi (Hz)")
        axes[1].set_ylabel("Magnitudo (dBFS)")
        axes[1].set_xlim([5, fs / 2])
        axes[1].set_ylim([-110, 0])
        axes[1].legend(fontsize=8)
        axes[1].grid(True, which="both", alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_fig_path, dpi=300)
        plt.close(fig)

    return metrics

# 6. EKSEKUSI BATCH PRAPROSES & EKSPOR DATASET PK-1

def run_batch_preprocessing(dataset_dir=None, preprocessed_dir=None, noisy_dir=None):
    """Menjalankan praproses penuh untuk seluruh dataset dan membangkitkan noisy_inputs."""
    pre_out = Path(preprocessed_dir) if preprocessed_dir else ROOT_DIR / "evaluation" / "preprocessed"
    noisy_out = Path(noisy_dir) if noisy_dir else ROOT_DIR / "evaluation" / "noisy_inputs"
    pre_out.mkdir(parents=True, exist_ok=True)
    noisy_out.mkdir(parents=True, exist_ok=True)

    fs = SYSTEM_SPECS["fs"]
    block_size = SYSTEM_SPECS["block_size"]
    dc = SYSTEM_SPECS["dc_blocker"]

    sos_dc, dc_info = design_dc_blocker(
        fs=fs, f_pass=dc["f_pass"], f_stop=dc["f_stop"], rp=dc["rp"], as_=dc["as"], return_info=True
    )

    print("=== Verifikasi Desain DC Blocker (buttord) ===")
    print(f"Orde: {dc_info['order']} ({dc_info['n_sos']} SOS) | f_-3dB (wn): {dc_info['f_3db_hz']} Hz")
    print(f"Gain @ {dc['f_stop']} Hz: {dc_info['gain_stop_db']} dB (target <= -{dc['as']} dB)")
    print(f"Gain @ {dc['f_pass']} Hz: {dc_info['gain_pass_db']} dB (target >= -{dc['rp']} dB)")
    print("Koefisien SOS:")
    print(sos_dc)
    print()

    items = discover_dataset_files(dataset_dir)
    summary_rows = []

    for i, item in enumerate(items):
        split, label, path = item["split"], item["label"], item["path"]
        raw_sig, _ = load_and_preprocess_audio(path, target_fs=fs, normalize=True)
        clean_sig = process_dc_blocker_blockwise(raw_sig, sos_dc, block_size=block_size)

        sf.write(pre_out / f"{label}_clean.wav", clean_sig, fs, subtype="PCM_16")
        metrics = analyze_and_plot_signal(
            raw_sig, clean_sig, fs, title_prefix=label, save_fig_path=pre_out / f"{label}_praproses.png"
        )

        if split in DEGRADE_PROFILES:
            gl, gh, r_snr = DEGRADE_PROFILES[split]
            noisy_sig = degrade_audio(clean_sig, fs, gl, gh, r_snr, seed=42 + i)
            sf.write(noisy_out / f"{label}_noisy.wav", noisy_sig, fs, subtype="FLOAT")

        row = {"split": split, "klip": label, "file_asal": path.name, **metrics}
        summary_rows.append(row)
        print(f"[OK] {label} -> Durasi: {metrics['durasi_s']}s | RMS: {metrics['rms_dbfs']} dBFS")

    if summary_rows:
        csv_path = pre_out / "ringkasan_praproses_pk1.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSelesai! {len(summary_rows)} file diproses. Ringkasan: {csv_path}")
    else:
        print("[PERINGATAN] Tidak ada file audio ditemukan di folder dataset/.")

    return summary_rows

if __name__ == "__main__":
    run_batch_preprocessing()