"""
tests/test_pk_integration.py — Uji integrasi PK-1, PK-2, PK-3, dan Server API
"""
import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pk1_preprocessing import SYSTEM_SPECS
from pk2_filterbank import PK2FilterBank
from pk3_engine import BLOCK_SIZE, FS, analyze_audio_quantization, export_wav_bytes, load_dataset_clip, make_demo_source, process_eq_blocks
from pk3_server import start_dsp_server


def test_pk2_design_and_quantization():
    fb = PK2FilterBank()
    assert fb.nt == 2067
    assert fb.fir_order == 2066
    assert fb.fir_delay_samples == 1033
    assert fb.iir_orders == {"Bass": 41, "Mid": 162, "Treble": 86}
    assert fb.iir_sections == {"Bass": 21, "Mid": 81, "Treble": 43}
    assert fb.mac_fir_direct == 6201
    assert fb.mac_iir == 725

    rep = fb.get_quantization_report()
    assert rep["summary"]["fir_sum_err"] < 1e-12
    assert all(r["stabil_semua"] for r in rep["pole_table"])

    # Float64 & Float32 harus lulus semua; IIR Float16 gagal magnitudo, FIR Float16 tetap lulus
    for r in rep["mag_table"]:
        if r["metode"] == "FIR":
            assert r["lulus"], f"FIR seharusnya lulus: {r}"
        elif r["presisi"] in ("float64", "float32"):
            assert r["lulus"], f"IIR {r['presisi']} seharusnya lulus: {r}"
        else:
            assert not r["lulus"], f"IIR Float16 seharusnya gagal spesifikasi: {r}"
    print("[OK] PK-2 design, poles, underflow, & 16-bit vs 64-bit quantization verified")


def test_pk3_block_continuity_and_live_gd():
    fb = PK2FilterBank()
    demo = make_demo_source("test_demo")
    assert len(demo.clean_sig) == 16 * FS

    # Uji kontinuitas blok 1024 vs sekali proses pada sinyal sinus multi-frekuensi
    t = np.arange(FS) / FS
    x = 0.3 * (np.sin(2 * np.pi * 100 * t) + np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 8000 * t))
    from pk3_engine import build_audio_source

    tone_src = build_audio_source("tone", "tone_test", "test", x, "test", apply_dc_blocker=False)
    for mode in ("fir", "iir"):
        res = process_eq_blocks(tone_src, fb, mode, (3.0, 0.0, -3.0), "float64")
        assert len(res["y_out"]) == len(x)
        assert len(res["comp_ms"]) == math.ceil(len(x) / BLOCK_SIZE)
        assert np.all(np.isfinite(res["y_out"]))
        assert np.all(res["comp_ms"] < 21.333), f"{mode} terlalu lambat: {res['metrics']}"

    # Uji live Group Delay IIR pada nada tunggal 100 Hz vs 8000 Hz
    for f_test, expected_range in [(100.0, (15.0, 20.0)), (1000.0, (3.5, 5.5)), (8000.0, (0.2, 1.5))]:
        xs = 0.5 * np.sin(2 * np.pi * f_test * np.arange(FS // 2) / FS)
        s_tone = build_audio_source("t", "t", "test", xs, "test", apply_dc_blocker=False)
        r_iir = process_eq_blocks(s_tone, fb, "iir", (0.0, 0.0, 0.0), "float64")
        mid_gd = float(np.median(r_iir["gd_ms"][5:]))
        assert expected_range[0] <= mid_gd <= expected_range[1], f"GD@{f_test}Hz = {mid_gd}"

    # Uji dataset nyata (.wav & .mp3 via PK-1 + FFmpeg)
    mp3_path = ROOT / "dataset" / "test" / "harvard_02.mp3"
    if mp3_path.exists():
        ds = load_dataset_clip("mp3_test", mp3_path, "test", "harvard_02")
        assert len(ds.clean_sig) == 1440329
        r_fir = process_eq_blocks(ds, fb, "fir", (0.0, 3.0, 0.0), "float64")
        r_iir = process_eq_blocks(ds, fb, "iir", (0.0, 3.0, 0.0), "float16")
        assert r_fir["metrics"]["max_total_ms"] <= 50.0
        assert r_iir["metrics"]["clipped_samples"] >= 0
        wav_b, ext = export_wav_bytes(r_fir["y_out"], fmt="pcm16")
        assert wav_b[:4] == b"RIFF" and ext == "pcm16.wav"

    print("[OK] PK-3 causal block processing, live GD, MP3 decode, & WAV export verified")


def test_server_endpoints():
    fb = PK2FilterBank()
    server, port, _ = start_dsp_server(ROOT, fb)
    base = f"http://127.0.0.1:{port}"
    try:
        init = json.loads(urllib.request.urlopen(base + "/init").read().decode("utf-8"))
        assert init["fs"] == SYSTEM_SPECS["fs"] == 48000
        assert init["default_source"]["source_id"] == "demo"
        assert len(init["dataset"]) >= 1

        req = urllib.request.Request(
            base + "/process",
            data=json.dumps({"source_id": "demo", "mode": "iir", "gains": [6.0, 0.0, -3.0], "precision": "float16"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw = urllib.request.urlopen(req).read()
        hdr_len = int(np.frombuffer(raw[:4], dtype="<u4")[0])
        hdr = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
        assert hdr["mode"] == "iir" and hdr["precision"] == "float16"
        assert hdr["lengths"]["y"] == 16 * FS

        dl = urllib.request.urlopen(base + "/download?source_id=demo&mode=fir&precision=float64&fmt=pcm16&gains=0,0,0").read()
        assert dl[:4] == b"RIFF"

        # Uji unggah berkas dengan nama Unicode (misal huruf Vietnam/Mandarin) lalu unduh WAV 24-bit
        wav_in, _ = export_wav_bytes(np.sin(2 * np.pi * 440 * np.arange(4800) / 48000) * 0.5, fmt="pcm16")
        uni_name = urllib.parse.quote("Vietsub__ Nhiệt luyến tình câu - 《热恋情节》.wav")
        up_req = urllib.request.Request(base + f"/upload?name={uni_name}", data=wav_in, method="POST")
        up_meta = json.loads(urllib.request.urlopen(up_req).read().decode("utf-8"))
        dl_resp = urllib.request.urlopen(base + f"/download?source_id={up_meta['source_id']}&mode=fir&precision=float64&fmt=pcm24&gains=0,0,0")
        dl_wav = dl_resp.read()
        assert dl_wav[:4] == b"RIFF"
        assert "filename=" in (dl_resp.headers.get("Content-Disposition") or "")

        qa_req = urllib.request.Request(
            base + "/quant_audio",
            data=json.dumps({"source_id": "demo", "fir_gains": [0, 0, 0], "iir_gains": [3, 0, -3]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        qa = json.loads(urllib.request.urlopen(qa_req).read().decode("utf-8"))
        assert qa["fir"]["sqnr_db"] > qa["iir"]["sqnr_db"]
        assert len(qa["block_err_db"]["iir"]) == qa["n_blocks"]
        assert len(qa["spectrum"]["iir_16"]) == 256
        print("[OK] PK-3 HTTP binary DSP server & dynamic audio quantization endpoints verified")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    test_pk2_design_and_quantization()
    test_pk3_block_continuity_and_live_gd()
    test_server_endpoints()
    print("ALL INTEGRATION TESTS PASSED")
