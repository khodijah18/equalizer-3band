import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from pk1_preprocessing import SYSTEM_SPECS, discover_dataset_files


# 1. KONFIGURASI DIREKTORI EVALUASI

PRE_DIR = ROOT_DIR / "evaluation" / "preprocessed"
NOISY_DIR = ROOT_DIR / "evaluation" / "noisy_inputs"
EQ_DIR = ROOT_DIR / "evaluation" / "eq_outputs"
RES_DIR = ROOT_DIR / "evaluation" / "results"

# 2. PERHITUNGAN METRIK SNR (LAG-ALIGNED & LEVEL-MATCHED)

def compute_snr(ref, proc, max_lag=2048, trim=2048):
    """Menyelaraskan delay FIR, memangkas transien tepi, menyamakan level, lalu hitung SNR (dB)."""
    n = min(len(ref), len(proc))
    ref, proc = ref[:n], proc[:n]

    corr = signal.correlate(proc, ref, mode="full", method="fft")
    lags = signal.correlation_lags(n, n, mode="full")
    mask = (lags >= -max_lag) & (lags <= max_lag)
    lag = lags[mask][np.argmax(corr[mask])]

    if lag > 0:
        proc, ref = proc[lag:], ref[: n - lag]
    elif lag < 0:
        ref, proc = ref[-lag:], proc[: n + lag]

    if len(ref) > 2 * trim:
        ref, proc = ref[trim:-trim], proc[trim:-trim]

    alpha = np.dot(ref, proc) / (np.dot(proc, proc) + 1e-12)
    proc = alpha * proc
    return float(10.0 * np.log10(np.mean(ref ** 2) / (np.mean((proc - ref) ** 2) + 1e-12)))

# 3. VISUALISASI SPEKTRUM BEFORE VS AFTER EQ

def save_spectrum(before, outputs, fs, label, save_path):
    """Menyimpan plot perbandingan spektrum FFT sebelum vs sesudah EQ."""
    plt.figure(figsize=(9, 4.5))
    series = [("Sebelum EQ", before, "gray")] + [
        (f"Sesudah ({k})", v, "#1f77b4" if k == "FIR" else "#d62728") for k, v in outputs.items()
    ]
    for name, sig, color in series:
        n = len(sig)
        freqs = np.fft.rfftfreq(n, 1 / fs)[1:]
        mag = 20 * np.log10(np.abs(np.fft.rfft(sig * np.hanning(n)))[1:] / (n / 2) + 1e-12)
        plt.semilogx(freqs, mag, label=name, color=color, alpha=0.85)

    plt.axvline(250, color="orange", linestyle=":", label="Crossover 250 Hz")
    plt.axvline(4000, color="purple", linestyle=":", label="Crossover 4 kHz")
    plt.title(f"Spektrum Before vs After EQ — {label}")
    plt.xlabel("Frekuensi (Hz)")
    plt.ylabel("Magnitudo (dBFS)")
    plt.xlim([20, 20000])
    plt.ylim([-110, 0])
    plt.legend(fontsize=8)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# 4. EKSEKUSI EVALUASI & EKSPOR TABEL SNR

def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    fs = SYSTEM_SPECS["fs"]
    rows = []

    for item in discover_dataset_files():
        split, label = item["split"], item["label"]
        clean_path = PRE_DIR / f"{label}_clean.wav"
        noisy_path = NOISY_DIR / f"{label}_noisy.wav"
        if not clean_path.exists():
            continue

        clean, _ = sf.read(clean_path, dtype="float64")
        has_ref = noisy_path.exists()

        if has_ref:
            inp, _ = sf.read(noisy_path, dtype="float64")
            snr_in = compute_snr(clean, inp)
        else:
            inp, snr_in = clean, None

        outputs = {}
        for key, tag in [("fir", "FIR"), ("iir", "IIR")]:
            out_wav = EQ_DIR / key / f"{label}_{key}.wav"
            if out_wav.exists():
                outputs[tag], _ = sf.read(out_wav, dtype="float64")

        rows.append({
            "split": split,
            "klip": label,
            "mode": "Sebelum EQ",
            "snr_in_db": round(snr_in, 2) if has_ref else "N/A",
            "snr_out_db": "-",
            "delta_snr_db": "-",
        })

        for tag, y_out in outputs.items():
            snr_out = compute_snr(clean, y_out) if has_ref else None
            rows.append({
                "split": split,
                "klip": label,
                "mode": f"Sesudah ({tag})",
                "snr_in_db": round(snr_in, 2) if has_ref else "N/A",
                "snr_out_db": round(snr_out, 2) if has_ref else "N/A",
                "delta_snr_db": round(snr_out - snr_in, 2) if has_ref else "N/A",
            })

        save_spectrum(inp, outputs, fs, label, RES_DIR / f"{label}_spektrum.png")
        print(f"[OK] {label} | SNR In: {round(snr_in, 2) if has_ref else 'N/A'} dB | EQ: {list(outputs.keys()) or 'Belum ada'}")

    if not rows:
        print("[PERINGATAN] Tidak ada data di evaluation/preprocessed/. Jalankan pk1_preprocessing.py dulu.")
        return

    with open(RES_DIR / "hasil_snr.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSelesai! Hasil evaluasi tersimpan di: {RES_DIR / 'hasil_snr.csv'}")

if __name__ == "__main__":
    main()