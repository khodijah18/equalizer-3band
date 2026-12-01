import os
import numpy as np
import soundfile as sf
import librosa
from scipy import signal
import matplotlib.pyplot as plt

# 1. BASELINE SPESIFIKASI KUANTITATIF SISTEM

SYSTEM_SPECS = {
    "fs": 48000,               # Frekuensi sampling standar (Hz)
    "block_size": 1024,        # Ukuran blok streaming (21.33 ms per blok)
    "dc_blocker": {
        "f_stop": 5.0,         # Stopband DC Blocker (Hz)
        "f_pass": 20.0,        # Passband DC Blocker (Hz)
        "order": 4,            # IIR Butterworth Orde 4 (2 SOS)
        "rp": 1.0,             # Passband ripple max (dB)
        "as": 40.0             # Stopband attenuation min (dB)
    },
    "bands": {
        "low":  {"type": "lowpass",  "f_pass": 220.0, "f_stop": 280.0, "fc": 250.0},
        "mid":  {"type": "bandpass", "f_stop1": 220.0, "f_pass1": 280.0, "f_pass2": 3800.0, "f_stop2": 4200.0},
        "high": {"type": "highpass", "f_stop": 3800.0, "f_pass": 4200.0, "fc": 4000.0}
    },
    "filter_tolerance": {
        "rp": 1.0,             # Passband ripple <= 1 dB
        "as": 40.0             # Stopband attenuation >= 40 dB
    }
}

# 2. MODUL DECODER, RESAMPLER & NORMALISASI (KOMPATIBEL FILE LOKAL & WEB)

def load_and_preprocess_audio(file_input, target_fs=48000, normalize=True):
    """
    Menerima path file lokal (str) maupun objek file upload dari web (BytesIO).
    Mengubah ke mono, resampling ke 48 kHz floating-point, dan normalisasi puncak.
    """
    if isinstance(file_input, str) and not os.path.exists(file_input):
        raise FileNotFoundError(f"File tidak ditemukan: {file_input}")

    y, fs = librosa.load(file_input, sr=target_fs, mono=True)
    y = y.astype(np.float64)

    if normalize and np.max(np.abs(y)) > 0:
        y = 0.95 * (y / np.max(np.abs(y)))

    return y, fs

# 3. PERANCANGAN & PEMROSESAN BLOK DC BLOCKER (IIR BUTTERWORTH ORDE 4)

def design_dc_blocker(fs=48000, fc=20.0, order=4):
    """
    Merancang IIR Butterworth High-Pass Filter Orde 4 (2 SOS) untuk DC Blocker.
    """
    sos = signal.butter(order, fc, btype='highpass', fs=fs, output='sos')
    return sos

def process_dc_blocker_blockwise(audio_signal, sos, block_size=1024):
    """
    Memproses sinyal secara kausal per blok (N=1024 sampel) dengan menyimpan
    state antarblok (zi -> zf) agar bebas diskontinuitas (siap untuk PK-3).
    """
    num_samples = len(audio_signal)
    output_signal = np.zeros_like(audio_signal)
    zi = np.zeros((sos.shape[0], 2), dtype=np.float64)

    for start in range(0, num_samples, block_size):
        end = min(start + block_size, num_samples)
        block = audio_signal[start:end]
        filtered_block, zi = signal.sosfilt(sos, block, zi=zi)
        output_signal[start:end] = filtered_block

    return output_signal

# 4. EKSTRAKSI WAVEFORM & SPEKTRUM FFT SEBELUM DIPROSES EQUALIZER

def analyze_and_plot_signal(raw_sig, clean_sig, fs, title_prefix, save_fig_path):
    """
    Menghitung metrik sinyal asli dan menyimpan grafik Waveform & Spektrum FFT.
    """
    duration = len(raw_sig) / fs
    dc_offset_before = np.mean(raw_sig)
    dc_offset_after = np.mean(clean_sig)
    rms_level = np.sqrt(np.mean(clean_sig**2))

    N_fft = len(clean_sig)
    freqs = np.fft.rfftfreq(N_fft, d=1/fs)
    window = np.hanning(N_fft)

    fft_raw = 20 * np.log10(np.abs(np.fft.rfft(raw_sig * window)) / (N_fft / 2) + 1e-12)
    fft_clean = 20 * np.log10(np.abs(np.fft.rfft(clean_sig * window)) / (N_fft / 2) + 1e-12)

    t = np.arange(len(raw_sig)) / fs
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    axes[0].plot(t, raw_sig, label='Sebelum DC Blocker', alpha=0.6, color='gray')
    axes[0].plot(t, clean_sig, label='Sesudah DC Blocker (HPF 20 Hz)', alpha=0.8, color='#1f77b4')
    axes[0].set_title(f"{title_prefix} - Waveform Domain Waktu (Durasi: {duration:.2f} s)")
    axes[0].set_xlabel("Waktu (detik)")
    axes[0].set_ylabel("Amplitudo (Normalized)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogx(freqs[1:], fft_raw[1:], label='Spektrum Sebelum DC Blocker', alpha=0.6, color='gray')
    axes[1].semilogx(freqs[1:], fft_clean[1:], label='Spektrum Sesudah DC Blocker', alpha=0.9, color='#d62728')
    axes[1].axvline(20, color='green', linestyle='--', label='Cut-off DC Blocker (20 Hz)')
    axes[1].axvline(250, color='orange', linestyle=':', label='Crossover Low-Mid (250 Hz)')
    axes[1].axvline(4000, color='purple', linestyle=':', label='Crossover Mid-High (4 kHz)')
    axes[1].set_title(f"{title_prefix} - Spektrum Frekuensi Asli (fs = {fs} Hz)")
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("Magnitudo (dBFS)")
    axes[1].set_xlim([5, fs / 2])
    axes[1].set_ylim([-110, 0])
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_fig_path, dpi=300)
    plt.close()

    return {
        "durasi_detik": round(duration, 2),
        "jumlah_sampel": len(clean_sig),
        "jumlah_blok_1024": int(np.ceil(len(clean_sig) / 1024)),
        "dc_offset_awal": f"{dc_offset_before:.6f}",
        "dc_offset_akhir": f"{dc_offset_after:.6f}",
        "rms_dbfs": round(20 * np.log10(rms_level + 1e-12), 2)
    }


# 5. EKSEKUSI UTAMA UNTUK DATASET UJI KELOMPOK

if __name__ == "__main__":
    os.makedirs("output_pk1", exist_ok=True)

    # Sesuaikan nama file mentah di dalam folder raw_audio/
    dataset_files = {
        "Klip_1_Ucapan": "raw_audio/ucapan.wav",
        "Klip_2_Musik":  "raw_audio/musik.wav"
    }

    sos_dc = design_dc_blocker(fs=SYSTEM_SPECS["fs"], fc=SYSTEM_SPECS["dc_blocker"]["f_pass"], order=4)
    print(f"Koefisien SOS DC Blocker (2 tingkat biquad):\n{sos_dc}\n")

    for label, filepath in dataset_files.items():
        if os.path.exists(filepath):
            raw_audio, fs = load_and_preprocess_audio(filepath, target_fs=48000)
            clean_audio = process_dc_blocker_blockwise(raw_audio, sos_dc, block_size=1024)

            out_wav = f"output_pk1/{label}_clean.wav"
            sf.write(out_wav, clean_audio, fs, subtype='PCM_16')

            out_png = f"output_pk1/{label}_analisis_awal.png"
            stats = analyze_and_plot_signal(raw_audio, clean_audio, fs, label, out_png)

            print(f"=== Hasil {label} ===")
            for k, v in stats.items():
                print(f"  {k}: {v}")
            print(f"  File tersimpan: {out_wav} & {out_png}\n")
        else:
            print(f"[INFO] Letakkan file '{filepath}' di folder raw_audio/ terlebih dahulu.")