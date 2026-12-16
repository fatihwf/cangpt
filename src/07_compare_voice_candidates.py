#!/usr/bin/env python3
"""07_compare_voice_candidates.py — Aday AI ses kliplerini CanGPT ile kıyaslar ve HTML dinleme paneli üretir.

Kullanım:
    python src/07_compare_voice_candidates.py
    # output/voice_id_check/turkish_tests/ içine yeni ses (wav/mp3/m4a) attıktan sonra tekrar çalıştırın.
"""

from __future__ import annotations

import gc
import html
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv
from pyannote.audio import Inference, Model
from scipy.signal import correlate, resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOICE_DIR = PROJECT_ROOT / "output" / "voice_id_check"
TR_TESTS_DIR = VOICE_DIR / "turkish_tests"
HTML_OUT = VOICE_DIR / "compare_voices.html"
REF_FULL = VOICE_DIR / "00_cangpt_gercek_14s.wav"
REF_SHORT = VOICE_DIR / "00_cangpt_test_cumlesi_5s.wav"
TEST_SENTENCE = "Dinle şimdi çok dikkatli anlatıyorum çünkü bu teknik detaylar kolay kolay açıklanmaz."

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
TARGET_SR = 16000


def load_any_audio_16k(path: Path) -> np.ndarray:
    """WAV/MP3/M4A/WEBM dosyasını 16 kHz mono float32 olarak yükler."""
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    else:
        with tempfile.TemporaryDirectory(prefix="cangpt_cmp_") as tmp:
            tmp_wav = Path(tmp) / "conv.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(path),
                    "-ar",
                    str(TARGET_SR),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(tmp_wav),
                ],
                check=True,
            )
            y, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)

    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        g = int(np.gcd(sr, TARGET_SR))
        y = resample_poly(y, TARGET_SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def estimate_f0_median(y: np.ndarray, sr: int = TARGET_SR) -> float:
    """Basit otokorelasyon ile medyan temel frekans (Hz) tahmini."""
    fl, hop = int(0.04 * sr), int(0.01 * sr)
    f0s: list[float] = []
    for i in range(0, len(y) - fl, hop):
        fr = y[i : i + fl]
        if float(np.sqrt(np.mean(fr**2))) < 0.015:
            continue
        fr = fr - fr.mean()
        c = correlate(fr, fr, mode="full")[fl - 1 :]
        lo, hi = int(sr / 320), int(sr / 70)
        seg = c[lo:hi]
        if len(seg) == 0 or c[0] <= 0:
            continue
        p = int(np.argmax(seg))
        if seg[p] / c[0] > 0.45:
            f0s.append(sr / (p + lo))
    return float(np.median(f0s)) if f0s else 0.0


def build_html(rows: list[dict[str, Any]]) -> str:
    cards = []
    for row in rows:
        rel_src = row["rel_path"].replace("\\", "/")
        badge = "REFERANS (GERÇEK)" if row["is_ref"] else (
            "AYNI TÜRKÇE METİN" if row["group"] == "turkish_tests" else "İNGİLİZCE ÖRNEK"
        )
        badge_cls = "ref" if row["is_ref"] else ("tr" if row["group"] == "turkish_tests" else "en")
        score_bar = max(0, min(100, int(round(max(row["sim_short"], row["sim_full"]) * 100))))
        cards.append(
            f"""
            <div class="card {badge_cls}">
              <div class="top">
                <span class="name">{html.escape(row['label'])}</span>
                <span class="badge {badge_cls}">{badge}</span>
              </div>
              <div class="metrics">
                <span>5 sn Kesit Skoru: <b>{row['sim_short']:+.3f}</b></span>
                <span>14 sn Anchor Skoru: <b>{row['sim_full']:+.3f}</b></span>
                <span>F0 Medyan: <b>{row['f0_hz']:.1f} Hz</b></span>
                <span>Süre: <b>{row['dur_sec']:.1f} sn</b></span>
              </div>
              <div class="bar-wrap"><div class="bar" style="width:{score_bar}%"></div></div>
              <audio controls preload="metadata" src="{html.escape(rel_src)}"></audio>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <title>CanGPT Ses Kimliği Karşılaştırma Paneli</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 920px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px; font-size: 22px; }}
    .sub {{ color: #94a3b8; margin-bottom: 18px; line-height: 1.5; }}
    .sentence-box {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; margin-bottom: 20px; }}
    .sentence-box code {{ color: #38bdf8; font-size: 15px; display: block; margin-top: 6px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 14px 16px; margin-bottom: 12px; }}
    .card.ref {{ border-color: #22c55e; }}
    .card.tr {{ border-color: #38bdf8; }}
    .top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
    .name {{ font-weight: 700; font-size: 15px; }}
    .badge {{ font-size: 11px; padding: 3px 8px; border-radius: 999px; font-weight: 600; }}
    .badge.ref {{ background: #14532d; color: #86efac; }}
    .badge.tr {{ background: #0c4a6e; color: #7dd3fc; }}
    .badge.en {{ background: #334155; color: #cbd5e1; }}
    .metrics {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: #cbd5e1; margin-bottom: 8px; }}
    .bar-wrap {{ height: 6px; background: #0f172a; border-radius: 999px; overflow: hidden; margin-bottom: 10px; }}
    .bar {{ height: 100%; background: linear-gradient(90deg, #38bdf8, #22c55e); }}
    audio {{ width: 100%; height: 36px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>CanGPT Ses Kimliği — Yan Yana Dinleme &amp; WeSpeaker Skorları</h1>
    <div class="sub">
      Aşağıdaki gerçek CanGPT sesini aday seslerle yan yana dinleyebilirsin.<br/>
      Yeni Türkçe test seslerini <code>output/voice_id_check/turkish_tests/</code> klasörüne atıp
      <code>python src/07_compare_voice_candidates.py</code> çalıştırdığında bu sayfa otomatik güncellenir.
    </div>
    <div class="sentence-box">
      <b>Birebir Türkçe Karşılaştırma Cümlesi (5 sn kesit):</b>
      <code>{html.escape(TEST_SENTENCE)}</code>
    </div>
    {''.join(cards)}
  </div>
</body>
</html>
"""


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN bulunamadı.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", token=token)
    inf = Inference(model, window="whole", device=torch.device(device))

    def embed(y: np.ndarray) -> np.ndarray:
        e = inf({"waveform": torch.from_numpy(y).unsqueeze(0), "sample_rate": TARGET_SR})
        arr = np.asarray(e, dtype=np.float32).reshape(-1)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    try:
        e_full = embed(load_any_audio_16k(REF_FULL))
        e_short = embed(load_any_audio_16k(REF_SHORT))

        files: list[tuple[str, Path]] = []
        for p in sorted(VOICE_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                files.append(("root", p))
        if TR_TESTS_DIR.exists():
            for p in sorted(TR_TESTS_DIR.iterdir()):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                    files.append(("turkish_tests", p))

        rows: list[dict[str, Any]] = []
        for group, p in files:
            y = load_any_audio_16k(p)
            e = embed(y)
            sim_full = float(np.dot(e, e_full))
            sim_short = float(np.dot(e, e_short))
            f0 = estimate_f0_median(y)
            rel = str(p.relative_to(VOICE_DIR))
            is_ref = p.name.startswith("00_cangpt_")
            rows.append(
                {
                    "label": p.stem,
                    "rel_path": rel,
                    "group": group,
                    "is_ref": is_ref,
                    "sim_full": sim_full,
                    "sim_short": sim_short,
                    "f0_hz": f0,
                    "dur_sec": len(y) / TARGET_SR,
                }
            )
    finally:
        del inf, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Referanslar üstte, sonra Türkçe testler skora göre, sonra İngilizce örnekler
    rows.sort(
        key=lambda r: (
            0 if r["is_ref"] else (1 if r["group"] == "turkish_tests" else 2),
            -max(r["sim_short"], r["sim_full"]),
        )
    )

    HTML_OUT.write_text(build_html(rows), encoding="utf-8")
    print(f"=== CanGPT Ses Kıyaslama Özeti ({len(rows)} klip) ===")
    for r in rows:
        print(
            f"  {r['label']:<30} | 5s={r['sim_short']:+.3f} | 14s={r['sim_full']:+.3f} | "
            f"F0={r['f0_hz']:5.1f} Hz | {r['dur_sec']:4.1f}s"
        )
    print(f"\n[HAZIR] Dinleme paneli: {HTML_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
