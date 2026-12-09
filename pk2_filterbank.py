"""
pk2_filterbank.py — Modul Filter Bank 3-Band & Analisis Kuantisasi (PK-2)
==========================================================================
Diadaptasi langsung dari notebook PK-2 (`PK2_Revisi_Input_Audio.ipynb`) dan
diselaraskan dengan spesifikasi `SYSTEM_SPECS` pada `pk1_preprocessing.py`:
  - fs = 48.000 Hz, blok = 1.024 sampel (21,333 ms)
  - FIR Kaiser: margin 45 dB, transisi 60 Hz -> nt = 2.067 tap (N = 2.066),
    beta = 3,9754, scale = False, delay konstan = 1.033 sampel (21,5208 ms)
  - IIR Butterworth SOS (cut-off nominal tetap + redistribusi gain pembilang):
    Bass orde 41 (21 SOS), Mid orde 162 (81 SOS), Treble orde 86 (43 SOS)
    Total 145 SOS (725 perkalian/sampel vs 6.201 FIR direct form = -88,31%)
  - Analisis Finite Precision: Float64 (64-bit) vs Float32 vs Float16 (16-bit)
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from pk1_preprocessing import SYSTEM_SPECS

FS: int = int(SYSTEM_SPECS["fs"])
BLOCK_SIZE: int = int(SYSTEM_SPECS["block_size"])
BAND_KEYS = ("Bass", "Mid", "Treble")
PRECISIONS = ("float64", "float32", "float16")
DTYPE_MAP = {
    "float64": np.float64,
    "float32": np.float32,
    "float16": np.float16,
}

# Spesifikasi tepi pita persis seperti Tabel 2 laporan PK-2
BAND_SPECS = {
    "Bass": ("lowpass", 250.0, (0.0, 220.0), [(280.0, 24000.0)]),
    "Mid": ("bandpass", [250.0, 4000.0], (280.0, 3800.0), [(0.0, 220.0), (4200.0, 24000.0)]),
    "Treble": ("highpass", 4000.0, (4200.0, 24000.0), [(0.0, 3800.0)]),
}

# Grid frekuensi log untuk kurva respons cepat di antarmuka (20 Hz - 24 kHz)
RF_N = 256
RF_LOG = np.geomspace(20.0, FS / 2.0, RF_N)

# Grid frekuensi log rapat untuk evaluasi group delay IIR live (512 titik)
GD_N = 512
GD_LOG = np.geomspace(20.0, 22000.0, GD_N)


def _db(h: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-300))


def _eval_metrics(h: np.ndarray, f_grid: np.ndarray, pb_range: tuple, sb_ranges: list) -> tuple:
    d = _db(h)
    pb = d[(f_grid >= pb_range[0]) & (f_grid <= pb_range[1])]
    sb = np.concatenate([d[(f_grid >= a) & (f_grid <= b)] for a, b in sb_ranges])
    return float(np.ptp(pb)), float(-np.max(sb)), float(np.min(pb)), float(np.max(pb))


def _is_spec_ok(m: tuple) -> bool:
    return m[0] <= 1.0 and m[1] >= 40.0 and m[2] >= -1.0 and m[3] <= 1.0


def _sos_poles(sos: np.ndarray) -> np.ndarray:
    return np.array([np.roots(row[3:]) for row in sos], dtype=np.complex128)


def _max_pole_shift(base_poles: np.ndarray, q_poles: np.ndarray) -> float:
    return float(
        max(
            min(np.max(np.abs(a - b)), np.max(np.abs(a - b[::-1])))
            for a, b in zip(base_poles, q_poles)
        )
    )


class PK2FilterBank:
    """Merancang & menyimpan filter bank FIR Kaiser dan IIR Butterworth (64/32/16-bit)."""

    def __init__(self, fs: int = FS, block_size: int = BLOCK_SIZE):
        self.fs = int(fs)
        self.block_size = int(block_size)

        # --- 1. Desain FIR Kaiser (Cell 6 PK-2) ---
        nt_awal, beta = signal.kaiserord(45.0, 60.0 / (self.fs / 2.0))
        self.nt = int(nt_awal + 1 - (nt_awal % 2))
        self.fir_order = self.nt - 1
        self.beta = float(beta)
        self.fir_delay_samples = self.fir_order // 2
        self.fir_delay_ms = self.fir_delay_samples / self.fs * 1000.0
        self.fft_size = 4096  # N_fft >= nt + block_size - 1 = 3090 -> valid overlap-save
        self.overlap = self.fft_size - self.block_size

        self.fir_coeffs: dict[str, dict[str, np.ndarray]] = {p: {} for p in PRECISIONS}
        self.fir_rfft: dict[str, dict[str, np.ndarray]] = {p: {} for p in PRECISIONS}

        fir_base = {
            k: signal.firwin(
                self.nt, c, fs=self.fs, window=("kaiser", self.beta), pass_zero=t, scale=False
            ).astype(np.float64)
            for k, (t, c, _, _) in BAND_SPECS.items()
        }
        for p in PRECISIONS:
            dt = DTYPE_MAP[p]
            for k in BAND_KEYS:
                bq = fir_base[k].astype(dt).astype(np.float64)
                self.fir_coeffs[p][k] = bq
                self.fir_rfft[p][k] = np.fft.rfft(bq, n=self.fft_size)

        # --- 2. Desain IIR Butterworth SOS + Redistribusi Gain (Cell 6 PK-2) ---
        self.iir_raw: dict[str, np.ndarray] = {}
        self.iir_sos: dict[str, dict[str, np.ndarray]] = {p: {} for p in PRECISIONS}
        self.iir_orders: dict[str, int] = {}
        self.iir_proto_orders: dict[str, int] = {}

        for k, (t, c, pb, sb) in BAND_SPECS.items():
            edges = np.unique([*pb, *[v for band in sb for v in band]])
            pm = (edges >= pb[0]) & (edges <= pb[1])
            sm = np.zeros(len(edges), dtype=bool)
            for lo, hi in sb:
                sm |= (edges >= lo) & (edges <= hi)

            wp = pb[1] if t == "lowpass" else pb[0] if t == "highpass" else list(pb)
            ws = sb[0][0] if t == "lowpass" else sb[0][1] if t == "highpass" else [sb[0][1], sb[1][0]]
            na, _ = signal.buttord(wp, ws, 1.0, 40.0, fs=self.fs)

            lo_ord, hi_ord = max(1, int(na)), 200
            while lo_ord < hi_ord:
                mid_ord = (lo_ord + hi_ord) // 2
                sos_try = signal.butter(mid_ord, c, btype=t, fs=self.fs, output="sos")
                d = _db(signal.sosfreqz(sos_try, worN=edges, fs=self.fs)[1])
                if np.ptp(d[pm]) <= 1.0 and d[pm].min() >= -1.0 and d[pm].max() <= 1.0 and d[sm].max() <= -40.0:
                    hi_ord = mid_ord
                else:
                    lo_ord = mid_ord + 1

            chosen_ord = lo_ord
            chosen_sos = signal.butter(chosen_ord, c, btype=t, fs=self.fs, output="sos")
            d_chk = _db(signal.sosfreqz(chosen_sos, worN=edges, fs=self.fs)[1])
            if not (np.ptp(d_chk[pm]) <= 1.0 and d_chk[pm].min() >= -1.0 and d_chk[pm].max() <= 1.0 and d_chk[sm].max() <= -40.0):
                raise RuntimeError(f"Tidak memenuhi spesifikasi: {k}")

            self.iir_raw[k] = chosen_sos.copy()
            # Redistribusi gain pembilang agar Float32/Float16 tidak underflow menjadi nol
            peak = np.max(np.abs(chosen_sos[:, :3]), axis=1)
            g = np.exp(np.mean(np.log(peak)))
            chosen_sos[:, :3] *= (g / peak)[:, None]

            self.iir_proto_orders[k] = int(chosen_ord)
            self.iir_orders[k] = int(chosen_ord * (2 if t == "bandpass" else 1))

            for p in PRECISIONS:
                dt = DTYPE_MAP[p]
                self.iir_sos[p][k] = chosen_sos.astype(dt).astype(np.float64)

        self.iir_sections = {k: int(len(self.iir_sos["float64"][k])) for k in BAND_KEYS}
        self.mac_fir_direct = int(3 * self.nt)
        self.mac_fir_sym = int(3 * ((self.nt + 1) // 2))
        self.mac_iir = int(sum(5 * n for n in self.iir_sections.values()))
        self.mac_reduction_pct = float(100.0 * (self.mac_fir_direct - self.mac_iir) / self.mac_fir_direct)

        # --- 3. Prekomputasi respons frekuensi cepat untuk UI & Group Delay live ---
        w_rf = 2.0 * np.pi * RF_LOG / self.fs
        self.band_resp_rf: dict[str, dict[str, dict[str, np.ndarray]]] = {
            "fir": {p: {} for p in PRECISIONS},
            "iir": {p: {} for p in PRECISIONS},
        }
        for p in PRECISIONS:
            for k in BAND_KEYS:
                self.band_resp_rf["fir"][p][k] = signal.freqz(self.fir_coeffs[p][k], worN=w_rf)[1]
                self.band_resp_rf["iir"][p][k] = signal.sosfreqz(self.iir_sos[p][k], worN=w_rf)[1]

        # Prekomputasi turunan fase (beda hingga +-0.5 Hz) untuk Group Delay IIR live
        df_gd = 0.5
        w_p = 2.0 * np.pi * (GD_LOG + df_gd) / self.fs
        w_m = 2.0 * np.pi * (GD_LOG - df_gd) / self.fs
        self._dw_gd = 2.0 * np.pi * df_gd / self.fs
        self._gd_hp: dict[str, dict[str, np.ndarray]] = {p: {} for p in PRECISIONS}
        self._gd_hm: dict[str, dict[str, np.ndarray]] = {p: {} for p in PRECISIONS}
        for p in PRECISIONS:
            for k in BAND_KEYS:
                self._gd_hp[p][k] = signal.sosfreqz(self.iir_sos[p][k], worN=w_p)[1]
                self._gd_hm[p][k] = signal.sosfreqz(self.iir_sos[p][k], worN=w_m)[1]

        self._quant_report_cache: dict | None = None

    def response_db(self, mode: str, gains_db: tuple | list, precision: str = "float64") -> np.ndarray:
        """Menghitung kurva respons magnitudo gabungan (dB) pada grid RF_LOG (256 titik)."""
        g = [10.0 ** (float(v) / 20.0) for v in gains_db]
        resp = self.band_resp_rf[mode][precision]
        h_tot = g[0] * resp["Bass"] + g[1] * resp["Mid"] + g[2] * resp["Treble"]
        return _db(h_tot)

    def combined_iir_group_delay_curve(self, gains_db: tuple | list, precision: str = "float64") -> np.ndarray:
        """
        Menghitung kurva group delay gabungan IIR (ms) pada grid GD_LOG (512 titik)
        untuk kombinasi gain slider saat ini.
        """
        g = [10.0 ** (float(v) / 20.0) for v in gains_db]
        hp_d = self._gd_hp[precision]
        hm_d = self._gd_hm[precision]
        hp = g[0] * hp_d["Bass"] + g[1] * hp_d["Mid"] + g[2] * hp_d["Treble"]
        hm = g[0] * hm_d["Bass"] + g[1] * hm_d["Mid"] + g[2] * hm_d["Treble"]
        dphi = np.angle(hp * np.conj(hm))
        gd_ms = (-dphi / (2.0 * self._dw_gd)) / self.fs * 1000.0
        # Jaga dari nilai negatif semu pada takik interferensi crossover
        return np.clip(gd_ms, 0.0, 80.0)

    def get_quantization_report(self) -> dict:
        """
        Menghitung laporan lengkap PK-2 (kuantisasi Float64 vs Float32 vs Float16,
        pergeseran kutub Z-plane, underflow SOS, rekonstruksi 0 dB, & group delay passband).
        """
        if self._quant_report_cache is not None:
            return self._quant_report_cache

        # Grid rapat 32.769 titik (resolusi ~0,73 Hz) + 4 tepi pita persis (220, 280, 3800, 4200 Hz)
        nfft_eval = 65536
        f_lin = np.linspace(0.0, self.fs / 2.0, nfft_eval // 2 + 1)
        f_edges = np.array([220.0, 280.0, 3800.0, 4200.0], dtype=np.float64)
        f_all = np.concatenate([f_lin, f_edges])
        sort_idx = np.argsort(f_all)
        f_sorted = f_all[sort_idx]
        _, uniq_idx = np.unique(f_sorted, return_index=True)
        f_dense = f_sorted[uniq_idx]

        # Hitung respons magnitudo padat dengan RFFT cepat untuk FIR dan sosfreqz untuk IIR
        hf_dense: dict[str, dict[str, np.ndarray]] = {p: {} for p in PRECISIONS}
        hi_dense: dict[str, dict[str, np.ndarray]] = {p: {} for p in PRECISIONS}
        for p in PRECISIONS:
            for k in BAND_KEYS:
                h_lin = np.fft.rfft(self.fir_coeffs[p][k], n=nfft_eval)
                h_edg = signal.freqz(self.fir_coeffs[p][k], worN=f_edges, fs=self.fs)[1]
                hf_dense[p][k] = np.concatenate([h_lin, h_edg])[sort_idx][uniq_idx]
                hi_dense[p][k] = signal.sosfreqz(self.iir_sos[p][k], worN=f_dense, fs=self.fs)[1]

        # Tabel kutub & shift (Tabel 7 PK-2)
        pole_rows = []
        pole_plot = {}
        for k in BAND_KEYS:
            p64 = _sos_poles(self.iir_sos["float64"][k])
            p32 = _sos_poles(self.iir_sos["float32"][k])
            p16 = _sos_poles(self.iir_sos["float16"][k])
            r64 = float(np.max(np.abs(p64)))
            r32 = float(np.max(np.abs(p32)))
            r16 = float(np.max(np.abs(p16)))
            s32 = _max_pole_shift(p64, p32)
            s16 = _max_pole_shift(p64, p16)
            pole_rows.append({
                "pita": k,
                "orde": self.iir_orders[k],
                "sos": self.iir_sections[k],
                "radius_64": r64,
                "radius_32": r32,
                "radius_16": r16,
                "margin_64": 1.0 - r64,
                "margin_16": 1.0 - r16,
                "shift_32": s32,
                "shift_16": s16,
                "stabil_semua": bool(r64 < 1.0 and r32 < 1.0 and r16 < 1.0),
            })

            f16_flat = p16.ravel()
            f64_flat = p64.ravel()
            f32_flat = p32.ravel()
            xlo = float(min(f16_flat.real.min(), f64_flat.real.min()))
            yhi = float(max(np.abs(f16_flat.imag).max(), np.abs(f64_flat.imag).max()))
            pad = max(0.008, (1.0 - xlo) * 0.14)
            # Filter kutub nol padding section orde-1 pada Bass agar zoom tidak tertarik ke 0
            nz_mask = np.abs(f64_flat) > 0.1
            if k == "Bass" and np.any(nz_mask):
                xlo = float(min(f16_flat[nz_mask].real.min(), f64_flat[nz_mask].real.min()))
                yhi = float(max(np.abs(f16_flat[nz_mask].imag).max(), np.abs(f64_flat[nz_mask].imag).max()))
                pad = max(0.008, (1.0 - xlo) * 0.25)

            pole_plot[k] = {
                "xlim": [round(xlo - pad, 5), round(1.0 + pad * 0.35, 5)],
                "ylim": [round(-yhi - pad, 5), round(yhi + pad, 5)],
                "float64": {"re": np.round(f64_flat.real, 6).tolist(), "im": np.round(f64_flat.imag, 6).tolist()},
                "float32": {"re": np.round(f32_flat.real, 6).tolist(), "im": np.round(f32_flat.imag, 6).tolist()},
                "float16": {"re": np.round(f16_flat.real, 6).tolist(), "im": np.round(f16_flat.imag, 6).tolist()},
            }

        # Tabel kinerja magnitudo (Tabel 4 + Tabel 8 PK-2) untuk IIR & FIR
        mag_rows = []
        for mode_label, h_dict in [("IIR", hi_dense), ("FIR", hf_dense)]:
            for k, (_, _, pb, sb) in BAND_SPECS.items():
                for p in PRECISIONS:
                    m = _eval_metrics(h_dict[p][k], f_dense, pb, sb)
                    mag_rows.append({
                        "metode": mode_label,
                        "pita": k,
                        "presisi": p,
                        "ripple_db": round(m[0], 6),
                        "redaman_db": round(m[1], 4),
                        "min_pb_db": round(m[2], 4),
                        "max_pb_db": round(m[3], 4),
                        "lulus": _is_spec_ok(m),
                    })

        # Tabel underflow pembilang SOS (Tambahan_Underflow PK-2)
        underflow_rows = []
        for k in BAND_KEYS:
            for p in PRECISIONS:
                dt = DTYPE_MAP[p]
                before = (np.flatnonzero(np.all(self.iir_raw[k].astype(dt)[:, :3] == 0, axis=1)) + 1).tolist()
                after = (np.flatnonzero(np.all(self.iir_sos["float64"][k].astype(dt)[:, :3] == 0, axis=1)) + 1).tolist()
                underflow_rows.append({
                    "pita": k,
                    "presisi": p,
                    "sebelum_distribusi": before,
                    "setelah_distribusi": after,
                })

        # Kurva plot magnitudo kuantisasi (IIR & FIR pada 256 titik log RF_LOG)
        mag_plot = {"freqs": np.round(RF_LOG, 2).tolist(), "iir": {}, "fir": {}}
        for p in PRECISIONS:
            mag_plot["iir"][p] = {
                k: np.round(np.clip(_db(self.band_resp_rf["iir"][p][k]), -95.0, 30.0), 3).tolist()
                for k in BAND_KEYS
            }
            mag_plot["fir"][p] = {
                k: np.round(np.clip(_db(self.band_resp_rf["fir"][p][k]), -95.0, 30.0), 3).tolist()
                for k in BAND_KEYS
            }

        # Rekonstruksi unity gain (0 dB) pada RF_LOG
        recon = {"freqs": np.round(RF_LOG, 2).tolist()}
        for mode_k in ("fir", "iir"):
            recon[mode_k] = {}
            for p in ("float64", "float16"):
                r = self.band_resp_rf[mode_k][p]
                s_h = r["Bass"] + r["Mid"] + r["Treble"]
                recon[mode_k][p] = np.round(np.clip(_db(s_h), -60.0, 25.0), 3).tolist()

        # Galat kernel FIR gabungan terhadap delay murni
        target_delta = np.zeros(self.nt, dtype=np.float64)
        target_delta[self.fir_delay_samples] = 1.0
        fir_sum_err = float(np.max(np.abs(sum(self.fir_coeffs["float64"].values()) - target_delta)))

        # Group delay passband ringkas (Tabel 9 PK-2)
        gd_rows = []
        for k, (_, _, pb, _) in BAND_SPECS.items():
            mask = (f_dense >= max(1.0, pb[0])) & (f_dense <= pb[1])
            ff = f_dense[mask]
            ph = np.unwrap(np.angle(hi_dense["float64"][k][mask]))
            gd_iir = -np.gradient(ph, ff) / (2.0 * np.pi) * 1000.0
            gd_rows.append({
                "pita": k,
                "fir_ms": round(self.fir_delay_ms, 3),
                "iir_min_ms": round(float(np.min(gd_iir)), 3),
                "iir_max_ms": round(float(np.max(gd_iir)), 3),
            })

        self._quant_report_cache = {
            "summary": {
                "fs": self.fs,
                "block_size": self.block_size,
                "buffering_ms": round(self.block_size / self.fs * 1000.0, 4),
                "fir_taps": self.nt,
                "fir_order": self.fir_order,
                "fir_beta": round(self.beta, 4),
                "fir_delay_samples": self.fir_delay_samples,
                "fir_delay_ms": round(self.fir_delay_ms, 4),
                "fir_sum_err": fir_sum_err,
                "iir_orders": self.iir_orders,
                "iir_sections": self.iir_sections,
                "iir_total_sos": int(sum(self.iir_sections.values())),
                "mac_fir_direct": self.mac_fir_direct,
                "mac_fir_sym": self.mac_fir_sym,
                "mac_iir": self.mac_iir,
                "mac_reduction_pct": round(self.mac_reduction_pct, 2),
            },
            "pole_table": pole_rows,
            "pole_plot": pole_plot,
            "mag_table": mag_rows,
            "mag_plot": mag_plot,
            "underflow_table": underflow_rows,
            "reconstruction": recon,
            "group_delay_table": gd_rows,
        }
        return self._quant_report_cache
