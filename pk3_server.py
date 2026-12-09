"""
pk3_server.py — Server API DSP Lokal Berbasis Thread untuk Streamlit (PK-3)
=============================================================================
Menjalankan `ThreadingHTTPServer` di `127.0.0.1` pada port acak yang tersedia
agar antarmuka interaktif Streamlit (`st.iframe`) memanggil mesin pemrosesan
blok Python (PK-1 + PK-2 + PK-3) secara langsung dengan transfer biner cepat.
"""

from __future__ import annotations

import json
import threading
import urllib.parse
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from pk2_filterbank import PK2FilterBank, RF_LOG
from pk3_engine import (
    BLOCK_SIZE,
    FS,
    AudioSource,
    analyze_audio_quantization,
    catalog_dataset,
    export_wav_bytes,
    load_dataset_clip,
    load_uploaded_bytes,
    make_demo_source,
    process_eq_blocks,
)


class DSPServerState:
    def __init__(self, root_dir: Path, fb: PK2FilterBank):
        self.root_dir = Path(root_dir)
        self.fb = fb
        self.lock = threading.Lock()
        self.sources: OrderedDict[str, AudioSource] = OrderedDict()
        self.catalog = catalog_dataset(self.root_dir)
        self.catalog_map = {item["id"]: item for item in self.catalog}
        self.latest_outputs: OrderedDict[tuple, tuple[np.ndarray, str]] = OrderedDict()

        # Muat sumber bawaan agar antarmuka langsung siap dipakai (demo atau dataset pertama)
        default_src = make_demo_source("demo")
        self.put_source(default_src)
        self.default_source_id = default_src.source_id

    def put_source(self, src: AudioSource) -> None:
        with self.lock:
            if src.source_id in self.sources:
                self.sources.move_to_end(src.source_id)
            self.sources[src.source_id] = src
            while len(self.sources) > 6:
                old_id, _ = self.sources.popitem(last=False)
                # Hapus cache output untuk source lama
                for key in [k for k in self.latest_outputs if k[0] == old_id]:
                    self.latest_outputs.pop(key, None)

    def get_source(self, source_id: str) -> AudioSource | None:
        with self.lock:
            return self.sources.get(source_id)

    def put_output(self, key: tuple, y_out: np.ndarray, base_name: str) -> None:
        with self.lock:
            self.latest_outputs[key] = (y_out, base_name)
            self.latest_outputs.move_to_end(key)
            while len(self.latest_outputs) > 16:
                self.latest_outputs.popitem(last=False)

    def get_output(self, key: tuple) -> tuple[np.ndarray, str] | None:
        with self.lock:
            return self.latest_outputs.get(key)


def _source_meta(src: AudioSource) -> dict:
    return {
        "source_id": src.source_id,
        "name": src.name,
        "split_tag": src.split_tag,
        "decoder": src.decoder,
        "fs": FS,
        "block_size": BLOCK_SIZE,
        "length": int(len(src.clean_sig)),
        "n_blocks": int(len(src.block_fdom_hz)),
        "pk1_metrics": src.pk1_metrics,
        "peaks_min": np.round(src.peaks_min, 5).tolist(),
        "peaks_max": np.round(src.peaks_max, 5).tolist(),
    }


def start_dsp_server(root_dir: Path, fb: PK2FilterBank) -> tuple[ThreadingHTTPServer, int, DSPServerState]:
    state = DSPServerState(root_dir, fb)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Expose-Headers", "Content-Disposition")
            self.send_header("Cache-Control", "no-store")

        def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: dict | None = None) -> None:
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, obj: dict) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length) if length > 0 else b""

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/health":
                self._send_json(200, {"ok": True})
                return

            if parsed.path == "/init":
                src = state.get_source(state.default_source_id)
                qrep = state.fb.get_quantization_report()
                self._send_json(
                    200,
                    {
                        "fs": FS,
                        "block_size": BLOCK_SIZE,
                        "rf_freqs": np.round(RF_LOG, 2).tolist(),
                        "dataset": [
                            {"id": d["id"], "split": d["split"], "label": d["label"], "title": d["title"]}
                            for d in state.catalog
                        ],
                        "quantization": qrep,
                        "default_source": _source_meta(src) if src else None,
                    },
                )
                return

            if parsed.path == "/source_pcm":
                sid = qs.get("source_id", [""])[0]
                src = state.get_source(sid)
                if src is None:
                    self._send_json(404, {"error": "Sumber audio tidak ditemukan."})
                    return
                raw_f32 = src.clean_sig.astype("<f4").tobytes()
                self._send_bytes(200, "application/octet-stream", raw_f32)
                return

            if parsed.path == "/download":
                sid = qs.get("source_id", [""])[0]
                mode = qs.get("mode", ["fir"])[0].lower()
                precision = qs.get("precision", ["float64"])[0].lower()
                fmt = qs.get("fmt", ["pcm16"])[0].lower()
                gains_str = qs.get("gains", ["0,0,0"])[0]
                try:
                    gains = tuple(float(x) for x in gains_str.split(","))
                    if len(gains) != 3:
                        raise ValueError
                except ValueError:
                    gains = (0.0, 0.0, 0.0)

                src = state.get_source(sid)
                if src is None:
                    self._send_json(404, {"error": "Sumber audio tidak ditemukan."})
                    return

                cache_key = (sid, mode, precision, tuple(round(g, 2) for g in gains))
                cached = state.get_output(cache_key)
                if cached is not None:
                    y_out, base_name = cached
                else:
                    res = process_eq_blocks(src, state.fb, mode, gains, precision)
                    y_out = res["y_out"]
                    base_name = Path(src.name.split(" (")[0]).stem
                    state.put_output(cache_key, y_out, base_name)

                wav_bytes, ext = export_wav_bytes(y_out, fmt=fmt, fs=FS)
                raw_stem = base_name if src.split_tag != "upload" else Path(src.name).stem
                safe_stem = "".join(c if (c.isascii() and (c.isalnum() or c in "-_")) else "_" for c in raw_stem)
                safe_stem = "_".join(filter(None, safe_stem.split("_")))[:48] or "audio"
                dl_name = f"{safe_stem}_{mode.upper()}_{precision}_{ext}"
                self._send_bytes(
                    200,
                    "audio/wav",
                    wav_bytes,
                    {"Content-Disposition": f'attachment; filename="{dl_name}"'},
                )
                return

            self._send_json(404, {"error": "Endpoint tidak ditemukan."})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/upload":
                filename = urllib.parse.unquote(qs.get("name", ["audio.wav"])[0])
                body = self._read_body()
                if not body:
                    self._send_json(400, {"error": "Berkas kosong."})
                    return
                try:
                    sid = "up_" + uuid.uuid4().hex[:10]
                    src = load_uploaded_bytes(sid, body, filename)
                    state.put_source(src)
                    self._send_json(200, _source_meta(src))
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if parsed.path == "/load_sample":
                try:
                    req = json.loads(self._read_body().decode("utf-8"))
                except Exception:
                    self._send_json(400, {"error": "Permintaan tidak valid."})
                    return
                item_id = req.get("id", "demo")
                try:
                    if item_id == "demo":
                        src = state.get_source("demo") or make_demo_source("demo")
                    else:
                        meta = state.catalog_map.get(item_id)
                        if meta is None:
                            self._send_json(404, {"error": f"Sampel '{item_id}' tidak ditemukan."})
                            return
                        sid = "ds_" + uuid.uuid4().hex[:8]
                        src = load_dataset_clip(sid, Path(meta["path"]), meta["split"], meta["label"])
                    state.put_source(src)
                    self._send_json(200, _source_meta(src))
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/process":
                try:
                    req = json.loads(self._read_body().decode("utf-8"))
                    sid = req["source_id"]
                    mode = str(req["mode"]).lower()
                    precision = str(req.get("precision", "float64")).lower()
                    gains = tuple(float(v) for v in req["gains"])
                    if len(gains) != 3:
                        raise ValueError("Gain harus 3 nilai (Low, Mid, High).")
                except Exception as exc:
                    self._send_json(400, {"error": f"Parameter proses tidak valid: {exc}"})
                    return

                src = state.get_source(sid)
                if src is None:
                    self._send_json(404, {"error": "Sumber audio tidak ditemukan."})
                    return

                res = process_eq_blocks(src, state.fb, mode, gains, precision)
                base_name = Path(src.name.split(" (")[0]).stem
                cache_key = (sid, mode, precision, tuple(round(g, 2) for g in gains))
                state.put_output(cache_key, res["y_out"], base_name)

                y_f32 = res["y_out"].astype("<f4")
                comp_f32 = res["comp_ms"].astype("<f4")
                gd_f32 = res["gd_ms"].astype("<f4")
                tot_f32 = res["total_ms"].astype("<f4")
                fdom_f32 = res["f_dom_hz"].astype("<f4")
                resp_act_f32 = res["resp_active"].astype("<f4")
                resp_ref_f32 = res["resp_ref64"].astype("<f4")

                header_obj = {
                    "mode": mode,
                    "precision": precision,
                    "play_scale": res["play_scale"],
                    "metrics": res["metrics"],
                    "lengths": {
                        "y": int(len(y_f32)),
                        "blocks": int(len(comp_f32)),
                        "resp": int(len(resp_act_f32)),
                    },
                }
                hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
                # Pad header agar total (4 + len(hdr)) habis dibagi 4 byte (aligned Float32Array)
                rem = (4 + len(hdr)) % 4
                if rem:
                    hdr += b" " * (4 - rem)

                hdr_len_bytes = np.uint32(len(hdr)).astype("<u4").tobytes()
                payload = b"".join(
                    [
                        hdr_len_bytes,
                        hdr,
                        y_f32.tobytes(),
                        comp_f32.tobytes(),
                        gd_f32.tobytes(),
                        tot_f32.tobytes(),
                        fdom_f32.tobytes(),
                        resp_act_f32.tobytes(),
                        resp_ref_f32.tobytes(),
                    ]
                )
                self._send_bytes(200, "application/octet-stream", payload)
                return

            if parsed.path == "/quant_audio":
                try:
                    req = json.loads(self._read_body().decode("utf-8"))
                    sid = req["source_id"]
                    fir_g = tuple(float(v) for v in req.get("fir_gains", [0.0, 0.0, 0.0]))
                    iir_g = tuple(float(v) for v in req.get("iir_gains", [0.0, 0.0, 0.0]))
                    if len(fir_g) != 3 or len(iir_g) != 3:
                        raise ValueError("Gain harus 3 nilai.")
                except Exception as exc:
                    self._send_json(400, {"error": f"Parameter tidak valid: {exc}"})
                    return

                src = state.get_source(sid)
                if src is None:
                    self._send_json(404, {"error": "Sumber audio tidak ditemukan."})
                    return

                res = analyze_audio_quantization(src, state.fb, fir_g, iir_g)
                self._send_json(200, res)
                return

            self._send_json(404, {"error": "Endpoint tidak ditemukan."})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, state
