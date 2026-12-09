"""
pk3_engine.py — Mesin Pemrosesan Blok Waktu Nyata 1024 Sampel (PK-3)
====================================================================
Mengintegrasikan:
  - PK-1 (`pk1_preprocessing.py`): decode audio (.wav/.mp3/.aac/.m4a/.ogg/.flac),
    resampling ke 48 kHz Mono Float64, normalisasi puncak 0.95, dan DC Blocker
    IIR Butterworth orde 4 per blok 1024 sampel.
  - PK-2 (`pk2_filterbank.py`): filter bank FIR Kaiser (2.067 tap) & IIR
    Butterworth SOS (145 section) pada presisi Float64 / Float32 / Float16.
  - PK-3: pemrosesan kausal per blok 1024 sampel (FIR overlap-save sepanjang
    M = 2.066 sampel; IIR sosfilt dengan state zi -> zf antarblok), pengukuran
    waktu komputasi per blok, serta perhitungan group delay & latensi total live
    untuk setiap spektrum blok yang dilewati.
"""

from __future__ import annotations

import io
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from pk1_preprocessing import (
    SYSTEM_SPECS,
    design_dc_blocker,
    discover_dataset_files,
    load_and_preprocess_audio,
    process_dc_blocker_blockwise,
)
from pk2_filterbank import BAND_KEYS, GD_LOG, PK2FilterBank, RF_LOG

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

FS: int = int(SYSTEM_SPECS["fs"])
BLOCK_SIZE: int = int(SYSTEM_SPECS["block_size"])
BUFFERING_MS: float = BLOCK_SIZE / FS * 1000.0  # 21.3333 ms

# Grid frekuensi spektrum blok (1025 bin untuk 2048-pt rfft)
SPEC_NFFT = 2048
SPEC_FREQS = np.fft.rfftfreq(SPEC_NFFT, 1.0 / FS)
SPEC_WIN = np.hanning(SPEC_NFFT).astype(np.float64)
SPEC_VALID_MASK = (SPEC_FREQS >= 20.0) & (SPEC_FREQS <= 20000.0)


@dataclass
class AudioSource:
    source_id: str
    name: str
    split_tag: str
    clean_sig: np.ndarray        # Float64, mono, 48 kHz, setelah DC Blocker PK-1
    raw_sig_len: int
    decoder: str
    pk1_metrics: dict
    peaks_min: np.ndarray        # 1200 bin amplop minimum untuk waveform cepat
    peaks_max: np.ndarray        # 1200 bin amplop maksimum untuk waveform cepat
    block_power: np.ndarray      # (n_blocks, 1025) spektrum daya per blok
    block_fdom_hz: np.ndarray    # (n_blocks,) frekuensi dominan tiap blok
    block_dbfs: np.ndarray       # (n_blocks,) level RMS dBFS tiap blok


def _decode_with_ffmpeg(file_bytes: bytes, suffix: str, target_fs: int = FS) -> np.ndarray:
    if imageio_ffmpeg is None:
        raise RuntimeError("Decoder non-WAV membutuhkan librosa atau imageio-ffmpeg.")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=suffix or ".audio", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg_exe,
            "-v", "error",
            "-nostdin",
            "-i", str(tmp_path),
            "-vn",
            "-ac", "1",
            "-ar", str(target_fs),
            "-f", "f64le",
            "-acodec", "pcm_f64le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            msg = proc.stderr.decode(errors="replace").strip() or "Gagal mendekode audio via FFmpeg."
            raise RuntimeError(msg)
        return np.frombuffer(proc.stdout, dtype="<f8").copy()
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _compute_waveform_peaks(sig: np.ndarray, num_bins: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    n = len(sig)
    if n == 0:
        return np.zeros(num_bins, dtype=np.float32), np.zeros(num_bins, dtype=np.float32)
    idx = np.linspace(0, n, num_bins + 1, dtype=np.int64)
    mn = np.zeros(num_bins, dtype=np.float32)
    mx = np.zeros(num_bins, dtype=np.float32)
    for i in range(num_bins):
        a, b = int(idx[i]), int(idx[i + 1])
        if b <= a:
            b = min(n, a + 1)
        seg = sig[a:b]
        mn[i] = float(np.min(seg))
        mx[i] = float(np.max(seg))
    return mn, mx


def _compute_block_spectra(sig: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Menghitung spektrum daya tiap blok 1024 sampel untuk evaluasi Group Delay live."""
    n = len(sig)
    n_blocks = max(1, math.ceil(n / BLOCK_SIZE))
    pad_len = n_blocks * BLOCK_SIZE - n
    sig_pad = np.pad(sig, (BLOCK_SIZE, pad_len), mode="constant")  # awali 1024 nol agar jendela 2048 pas di akhir blok

    power = np.empty((n_blocks, len(SPEC_FREQS)), dtype=np.float64)
    f_dom = np.empty(n_blocks, dtype=np.float32)
    rms_db = np.empty(n_blocks, dtype=np.float32)

    valid_idx = np.flatnonzero(SPEC_VALID_MASK)
    last_f = 1000.0
    for b in range(n_blocks):
        end = (b + 1) * BLOCK_SIZE + BLOCK_SIZE
        win_seg = sig_pad[end - SPEC_NFFT : end]
        blk_seg = sig_pad[end - BLOCK_SIZE : end]
        rms = float(np.sqrt(np.mean(blk_seg * blk_seg)))
        db_val = 20.0 * math.log10(max(rms, 1e-12))
        rms_db[b] = db_val

        spec = np.fft.rfft(win_seg * SPEC_WIN)
        pw = (spec.real * spec.real + spec.imag * spec.imag)
        power[b] = pw

        if db_val > -62.0:
            sub_pw = pw[valid_idx]
            pk_local = int(np.argmax(sub_pw))
            k = int(valid_idx[pk_local])
            # Interpolasi parabolik agar frekuensi dominan lebih halus dari lebar bin 23.4 Hz
            if 1 <= k < len(pw) - 1:
                a = math.log10(pw[k - 1] + 1e-24)
                c = math.log10(pw[k] + 1e-24)
                d = math.log10(pw[k + 1] + 1e-24)
                denom = a - 2.0 * c + d
                delta = 0.5 * (a - d) / denom if abs(denom) > 1e-12 else 0.0
                delta = max(-0.5, min(0.5, delta))
                freq = (k + delta) * (FS / SPEC_NFFT)
            else:
                freq = float(SPEC_FREQS[k])
            last_f = float(np.clip(freq, 20.0, 20000.0))
        f_dom[b] = last_f

    return power, f_dom, rms_db


def _compute_pk1_summary(raw_sig: np.ndarray, clean_sig: np.ndarray) -> dict:
    n = len(clean_sig)
    rms_val = float(np.sqrt(np.mean(clean_sig ** 2))) if n else 0.0
    rms_dbfs = 20.0 * math.log10(max(rms_val, 1e-12))
    # Analisis energi 3 pita memakai FFT (dibatasi maks 1.5M sampel agar cepat)
    sub = clean_sig[: min(n, FS * 40)]
    freqs = np.fft.rfftfreq(len(sub), 1.0 / FS)
    mag = np.abs(np.fft.rfft(sub * np.hanning(len(sub))))
    pw = mag * mag
    tot = float(np.sum(pw[freqs >= 20.0])) + 1e-12
    return {
        "durasi_s": round(n / FS, 2),
        "jumlah_sampel": int(n),
        "jumlah_blok": int(math.ceil(n / BLOCK_SIZE)),
        "dc_offset_awal": round(float(np.mean(raw_sig)), 6),
        "dc_offset_akhir": round(float(np.mean(clean_sig)), 6),
        "rms_dbfs": round(float(rms_dbfs), 2),
        "energi_low_pct": round(float(np.sum(pw[(freqs >= 20.0) & (freqs < 250.0)]) / tot * 100.0), 1),
        "energi_mid_pct": round(float(np.sum(pw[(freqs >= 250.0) & (freqs <= 4000.0)]) / tot * 100.0), 1),
        "energi_high_pct": round(float(np.sum(pw[freqs > 4000.0]) / tot * 100.0), 1),
    }


def build_audio_source(
    source_id: str,
    name: str,
    split_tag: str,
    raw_sig: np.ndarray,
    decoder: str,
    apply_dc_blocker: bool = True,
) -> AudioSource:
    dc = SYSTEM_SPECS["dc_blocker"]
    if apply_dc_blocker:
        sos_dc = design_dc_blocker(fs=FS, f_pass=dc["f_pass"], f_stop=dc["f_stop"], rp=dc["rp"], as_=dc["as"])
        clean_sig = process_dc_blocker_blockwise(raw_sig, sos_dc, block_size=BLOCK_SIZE)
    else:
        clean_sig = np.asarray(raw_sig, dtype=np.float64).copy()

    pk1_metrics = _compute_pk1_summary(raw_sig, clean_sig)
    mn, mx = _compute_waveform_peaks(clean_sig, 1200)
    block_power, block_fdom, block_dbfs = _compute_block_spectra(clean_sig)

    return AudioSource(
        source_id=source_id,
        name=name,
        split_tag=split_tag,
        clean_sig=clean_sig,
        raw_sig_len=len(raw_sig),
        decoder=decoder,
        pk1_metrics=pk1_metrics,
        peaks_min=mn,
        peaks_max=mx,
        block_power=block_power,
        block_fdom_hz=block_fdom,
        block_dbfs=block_dbfs,
    )


def load_uploaded_bytes(source_id: str, file_bytes: bytes, filename: str) -> AudioSource:
    """Memuat unggahan user (.wav/.mp3/.aac/.m4a/.ogg/.flac) lewat PK-1 + fallback FFmpeg."""
    suffix = Path(filename).suffix.lower()
    bio = io.BytesIO(file_bytes)
    decoder = "PK-1 (SoundFile)"
    try:
        raw_sig, _ = load_and_preprocess_audio(bio, target_fs=FS, normalize=True)
    except Exception:
        raw_sig = _decode_with_ffmpeg(file_bytes, suffix, target_fs=FS)
        peak = float(np.max(np.abs(raw_sig))) if raw_sig.size else 0.0
        if peak > 1e-12:
            raw_sig = raw_sig * (0.95 / peak)
        decoder = "PK-1 + FFmpeg (decode mono 48 kHz)"

    if raw_sig.size == 0 or not np.all(np.isfinite(raw_sig)):
        raise ValueError("Audio kosong atau mengandung nilai tidak valid.")

    return build_audio_source(source_id, filename, "upload", raw_sig, decoder, apply_dc_blocker=True)


def load_dataset_clip(source_id: str, path: Path, split_tag: str, label: str) -> AudioSource:
    """Memuat klip dari dataset PK-1 (`dataset/` atau `evaluation/noisy_inputs/`)."""
    data = path.read_bytes()
    src = load_uploaded_bytes(source_id, data, path.name)
    src.split_tag = split_tag
    src.name = f"{label} ({path.name})"
    return src


def make_demo_source(source_id: str = "demo") -> AudioSource:
    """Membangkitkan sinyal uji sintetis 16 detik (kick + bass + melodi mid + hi-hat)."""
    dur = 16
    n = FS * dur
    t = np.arange(n, dtype=np.float64) / FS
    notes = np.array([440.0, 494.0, 523.0, 587.0, 659.0, 587.0, 523.0, 494.0])
    beat = (t * 2.0) % 1.0
    kick = np.sin(2.0 * np.pi * 55.0 * t) * np.exp(-beat * 7.0) * 0.55
    bass = np.sin(2.0 * np.pi * 110.0 * t) * 0.14 * (0.6 + 0.4 * np.sin(2.0 * np.pi * 0.5 * t))
    f0 = notes[(np.floor(t * 2.0).astype(np.int64)) % len(notes)]
    lead_phase = 2.0 * np.pi * np.cumsum(f0) / FS
    env = np.exp(-beat * 2.2)
    lead = (np.sin(lead_phase) + 0.5 * np.sin(2.0 * lead_phase) + 0.25 * np.sin(3.0 * lead_phase)) * 0.17 * env
    rng = np.random.default_rng(12345)
    nz = rng.uniform(-1.0, 1.0, size=n)
    hat = np.r_[0.0, np.diff(nz)] * np.exp(-((t * 4.0) % 1.0) * 22.0) * 0.22
    sig = kick + bass + lead + hat
    pk = float(np.max(np.abs(sig)))
    sig = sig * (0.95 / pk)
    return build_audio_source(
        source_id=source_id,
        name="Sinyal demo (kick 55 Hz + bass 110 Hz + melodi mid + hi-hat)",
        split_tag="demo",
        raw_sig=sig,
        decoder="Generator Sinyal Sintetis 48 kHz",
        apply_dc_blocker=True,
    )


def catalog_dataset(root_dir: Path) -> list[dict]:
    """Mengembalikan daftar klip dataset PK-1 (clean & noisy jika tersedia)."""
    items = []
    for item in discover_dataset_files(root_dir / "dataset"):
        items.append({
            "id": f"ds:{item['split']}:{item['label']}",
            "split": item["split"],
            "label": item["label"],
            "title": f"[{item['split']}] {item['path'].name}",
            "path": str(item["path"]),
        })
    noisy_dir = root_dir / "evaluation" / "noisy_inputs"
    if noisy_dir.exists():
        for p in sorted(noisy_dir.glob("*_noisy.wav")):
            items.append({
                "id": f"noisy:{p.stem}",
                "split": "noisy_inputs",
                "label": p.stem,
                "title": f"[noisy] {p.name}",
                "path": str(p),
            })
    return items


def process_eq_blocks(
    source: AudioSource,
    fb: PK2FilterBank,
    mode: str,
    gains_db: tuple[float, float, float],
    precision: str = "float64",
) -> dict:
    """
    Menjalankan pemrosesan kausal per blok 1024 sampel pada Python untuk FIR atau IIR,
    mengukur waktu komputasi per blok (`time.perf_counter()`), dan menghitung
    Group Delay & Latensi Total live untuk setiap blok spektrum yang dilewati.
    """
    mode = mode.lower()
    if mode not in ("fir", "iir"):
        raise ValueError("Mode harus 'fir' atau 'iir'")
    if precision not in ("float64", "float32", "float16"):
        precision = "float64"

    x = source.clean_sig
    n = len(x)
    n_blocks = max(1, math.ceil(n / BLOCK_SIZE))
    gains_lin = [10.0 ** (float(g) / 20.0) for g in gains_db]

    y_out = np.empty(n, dtype=np.float64)
    comp_ms = np.empty(n_blocks, dtype=np.float32)

    if mode == "fir":
        # Overlap-save FFT dengan riwayat M = 2066 sampel (OLAP = 3072 >= 2066)
        nfft = fb.fft_size
        olap = fb.overlap
        h_fft = fb.fir_rfft[precision]
        h_comb = gains_lin[0] * h_fft["Bass"] + gains_lin[1] * h_fft["Mid"] + gains_lin[2] * h_fft["Treble"]
        buf = np.zeros(nfft, dtype=np.float64)

        for b in range(n_blocks):
            s = b * BLOCK_SIZE
            e = min(s + BLOCK_SIZE, n)
            xx = x[s:e]
            cur_len = len(xx)

            t0 = time.perf_counter()
            buf[:olap] = buf[BLOCK_SIZE:]
            if cur_len < BLOCK_SIZE:
                buf[olap : olap + cur_len] = xx
                buf[olap + cur_len :] = 0.0
            else:
                buf[olap:] = xx
            y_blk = np.fft.irfft(np.fft.rfft(buf) * h_comb, n=nfft)[olap : olap + cur_len]
            comp_ms[b] = (time.perf_counter() - t0) * 1000.0
            y_out[s:e] = y_blk
    else:
        # Kaskade SOS IIR Butterworth (145 SOS) dengan state zi -> zf per pita antarblok
        sos_bank = fb.iir_sos[precision]
        states = {k: np.zeros((len(sos_bank[k]), 2), dtype=np.float64) for k in BAND_KEYS}

        for b in range(n_blocks):
            s = b * BLOCK_SIZE
            e = min(s + BLOCK_SIZE, n)
            xx = x[s:e]

            t0 = time.perf_counter()
            acc = np.zeros(len(xx), dtype=np.float64)
            for k, g in zip(BAND_KEYS, gains_lin):
                z, states[k] = signal.sosfilt(sos_bank[k], xx, zi=states[k])
                acc += g * z
            comp_ms[b] = (time.perf_counter() - t0) * 1000.0
            y_out[s:e] = acc

    # Hitung Group Delay live per blok spektrum yang dilewati
    if mode == "fir":
        gd_ms = np.full(n_blocks, fb.fir_delay_ms, dtype=np.float32)
    else:
        # Kurva GD dan respon magnitudo gabungan IIR untuk gain aktif, diinterpolasi ke bin FFT spektrum blok
        gd_curve = fb.combined_iir_group_delay_curve(gains_db, precision)
        gd_bins = np.interp(SPEC_FREQS, GD_LOG, gd_curve)

        resp_db = fb.response_db("iir", gains_db, precision)
        mag2_bins = np.interp(SPEC_FREQS, RF_LOG, 10.0 ** (resp_db / 10.0))

        # Energi terfilter per bin spektrum pada tiap blok (hanya 20 Hz - 20 kHz)
        mask = SPEC_VALID_MASK
        w_power = source.block_power[:, mask] * mag2_bins[None, mask]
        sum_w = np.sum(w_power, axis=1)
        # Jika output hampir nol (misal cut/hening), fallback ke spektrum input
        fallback = sum_w < 1e-18
        if np.any(fallback):
            w_power[fallback] = source.block_power[fallback][:, mask]
            sum_w[fallback] = np.sum(w_power[fallback], axis=1) + 1e-18

        gd_live = (w_power @ gd_bins[mask]) / sum_w
        # Blok hening di bawah -62 dBFS gunakan GD pada 1 kHz / blok aktif sebelumnya
        gd_1k = float(np.interp(1000.0, GD_LOG, gd_curve))
        last_gd = gd_1k
        for b in range(n_blocks):
            if source.block_dbfs[b] > -62.0 and np.isfinite(gd_live[b]):
                last_gd = float(gd_live[b])
            else:
                gd_live[b] = last_gd
        gd_ms = gd_live.astype(np.float32)

    total_ms = (BUFFERING_MS + gd_ms + comp_ms).astype(np.float32)

    peak = float(np.max(np.abs(y_out))) if n else 0.0
    rms = float(np.sqrt(np.mean(y_out * y_out))) if n else 0.0
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    clipped_samples = int(np.count_nonzero(np.abs(y_out) > 1.0))

    # Untuk playback speaker yang aman bila kuantisasi Float16 atau +12 dB boost membuat |y| > 1.0
    play_scale = min(1.0, 0.98 / peak) if peak > 1.0 else 1.0
    y_play = (y_out * play_scale).astype(np.float32)

    resp_active = fb.response_db(mode, gains_db, precision).astype(np.float32)
    resp_ref64 = fb.response_db(mode, gains_db, "float64").astype(np.float32)

    return {
        "y_out": y_out,
        "y_play": y_play,
        "play_scale": float(play_scale),
        "comp_ms": comp_ms,
        "gd_ms": gd_ms,
        "total_ms": total_ms,
        "f_dom_hz": source.block_fdom_hz,
        "resp_active": resp_active,
        "resp_ref64": resp_ref64,
        "metrics": {
            "n_blocks": int(n_blocks),
            "buffering_ms": round(BUFFERING_MS, 2),
            "mean_comp_ms": round(float(np.mean(comp_ms)), 3),
            "max_comp_ms": round(float(np.max(comp_ms[min(2, n_blocks - 1) :])), 3) if n_blocks > 3 else round(float(np.max(comp_ms)), 3),
            "mean_gd_ms": round(float(np.mean(gd_ms)), 2),
            "min_gd_ms": round(float(np.min(gd_ms)), 2),
            "max_gd_ms": round(float(np.max(gd_ms)), 2),
            "mean_total_ms": round(float(np.mean(total_ms)), 2),
            "max_total_ms": round(float(np.max(total_ms)), 2),
            "pct_under_50ms": round(float(np.mean(total_ms <= 50.0) * 100.0), 1),
            "peak": round(peak, 4),
            "rms_dbfs": round(rms_dbfs, 2),
            "clipped_samples": clipped_samples,
            "clipped_pct": round(clipped_samples / max(1, n) * 100.0, 2),
        },
    }


def _run_fir_fast(x: np.ndarray, fb: PK2FilterBank, gains_lin: list[float], precision: str) -> np.ndarray:
    n = len(x)
    n_blocks = max(1, math.ceil(n / BLOCK_SIZE))
    nfft = fb.fft_size
    olap = fb.overlap
    h_fft = fb.fir_rfft[precision]
    h_comb = gains_lin[0] * h_fft["Bass"] + gains_lin[1] * h_fft["Mid"] + gains_lin[2] * h_fft["Treble"]
    buf = np.zeros(nfft, dtype=np.float64)
    y_out = np.empty(n, dtype=np.float64)
    for b in range(n_blocks):
        s = b * BLOCK_SIZE
        e = min(s + BLOCK_SIZE, n)
        xx = x[s:e]
        cur_len = len(xx)
        buf[:olap] = buf[BLOCK_SIZE:]
        if cur_len < BLOCK_SIZE:
            buf[olap : olap + cur_len] = xx
            buf[olap + cur_len :] = 0.0
        else:
            buf[olap:] = xx
        y_out[s:e] = np.fft.irfft(np.fft.rfft(buf) * h_comb, n=nfft)[olap : olap + cur_len]
    return y_out


def _run_iir_fast(x: np.ndarray, fb: PK2FilterBank, gains_lin: list[float], precision: str) -> np.ndarray:
    sos_bank = fb.iir_sos[precision]
    acc = np.zeros(len(x), dtype=np.float64)
    for k, g in zip(BAND_KEYS, gains_lin):
        acc += g * signal.sosfilt(sos_bank[k], x)
    return acc


def _sig_stats(y: np.ndarray) -> dict:
    n = len(y)
    if n == 0:
        return {"peak": 0.0, "rms_dbfs": -120.0, "clipped_samples": 0, "clipped_pct": 0.0}
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y * y)))
    clipped = int(np.count_nonzero(np.abs(y) > 1.0))
    return {
        "peak": round(peak, 4),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "clipped_samples": clipped,
        "clipped_pct": round(clipped / n * 100.0, 2),
    }


def _block_error_db(y64: np.ndarray, y16: np.ndarray) -> list[float]:
    n = len(y64)
    n_blocks = max(1, math.ceil(n / BLOCK_SIZE))
    diff = y64 - y16
    pad = n_blocks * BLOCK_SIZE - n
    if pad:
        diff = np.pad(diff, (0, pad), mode="constant")
    mat = diff.reshape(n_blocks, BLOCK_SIZE)
    rms = np.sqrt(np.mean(mat * mat, axis=1))
    db_arr = 20.0 * np.log10(np.maximum(rms, 1e-9))
    return np.round(np.clip(db_arr, -140.0, 20.0), 2).tolist()


def analyze_audio_quantization(
    source: AudioSource,
    fb: PK2FilterBank,
    fir_gains_db: tuple[float, float, float],
    iir_gains_db: tuple[float, float, float],
) -> dict:
    """
    Menghitung dampak nyata kuantisasi 64-bit vs 16-bit langsung pada audio yang diunggah
    (mengikuti konten spektral lagu & pengaturan slider aktif FIR/IIR).
    """
    x = source.clean_sig
    n = len(x)
    g_fir = [10.0 ** (float(v) / 20.0) for v in fir_gains_db]
    g_iir = [10.0 ** (float(v) / 20.0) for v in iir_gains_db]

    y_fir_64 = _run_fir_fast(x, fb, g_fir, "float64")
    y_fir_16 = _run_fir_fast(x, fb, g_fir, "float16")
    y_iir_64 = _run_iir_fast(x, fb, g_iir, "float64")
    y_iir_16 = _run_iir_fast(x, fb, g_iir, "float16")

    def pair_metrics(y64: np.ndarray, y16: np.ndarray) -> dict:
        diff = y64 - y16
        p64 = float(np.mean(y64 * y64))
        perr = float(np.mean(diff * diff))
        sqnr = 10.0 * math.log10((p64 + 1e-18) / (perr + 1e-18))
        return {
            "sqnr_db": round(sqnr, 2),
            "max_err": float(np.max(np.abs(diff))) if n else 0.0,
            "rmse_db": round(20.0 * math.log10(max(math.sqrt(perr), 1e-12)), 2),
            "s64": _sig_stats(y64),
            "s16": _sig_stats(y16),
        }

    # Spektrum Welch lagu aktif pada grid RF_LOG (256 titik log 20 Hz - 24 kHz)
    nper = min(8192, max(256, n))
    def welch_rf(sig: np.ndarray) -> list[float]:
        ff, psd = signal.welch(sig, fs=FS, nperseg=nper)
        db_vals = 10.0 * np.log10(np.maximum(psd, 1e-24))
        interp_vals = np.interp(RF_LOG, ff, db_vals)
        return np.round(np.clip(interp_vals, -140.0, 10.0), 2).tolist()

    return {
        "source_id": source.source_id,
        "source_name": source.name,
        "duration_s": round(n / FS, 2),
        "n_blocks": int(max(1, math.ceil(n / BLOCK_SIZE))),
        "fir_gains": list(fir_gains_db),
        "iir_gains": list(iir_gains_db),
        "fir": pair_metrics(y_fir_64, y_fir_16),
        "iir": pair_metrics(y_iir_64, y_iir_16),
        "block_err_db": {
            "fir": _block_error_db(y_fir_64, y_fir_16),
            "iir": _block_error_db(y_iir_64, y_iir_16),
        },
        "spectrum": {
            "freqs": np.round(RF_LOG, 2).tolist(),
            "input": welch_rf(x),
            "fir_64": welch_rf(y_fir_64),
            "fir_16": welch_rf(y_fir_16),
            "iir_64": welch_rf(y_iir_64),
            "iir_16": welch_rf(y_iir_16),
        },
    }


def export_wav_bytes(y_out: np.ndarray, fmt: str = "pcm16", fs: int = FS) -> tuple[bytes, str]:
    """Mengekspor hasil ke WAV (PCM_16, PCM_24, atau DOUBLE Float64 sesuai PK-2)."""
    bio = io.BytesIO()
    peak = float(np.max(np.abs(y_out))) if len(y_out) else 0.0
    if fmt == "float64":
        sf.write(bio, y_out, fs, format="WAV", subtype="DOUBLE")
        ext = "float64.wav"
    elif fmt == "pcm24":
        scale = min(1.0, 0.98 / peak) if peak > 1.0 else 1.0
        sf.write(bio, y_out * scale, fs, format="WAV", subtype="PCM_24")
        ext = "pcm24.wav"
    else:
        scale = min(1.0, 0.98 / peak) if peak > 1.0 else 1.0
        sf.write(bio, y_out * scale, fs, format="WAV", subtype="PCM_16")
        ext = "pcm16.wav"
    return bio.getvalue(), ext
