#!/usr/bin/env python3
"""25_build_arbor_tts_dataset.py — 44.1kHz Demucs vokallerinden saf 22.05kHz CanGPT-Arbor Piper TTS veri seti üretir.

Çıktı (piper_tts.train LJSpeech CSV formatı):
  training_outputs/arbor_tts/dataset/wavs/arbor_0001.wav ...
  training_outputs/arbor_tts/dataset/metadata.csv  (dosya|metin)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEGMENTS_DIR = PROJECT_ROOT / "data" / "raw_mined"
DEMUCS_DIR = PROJECT_ROOT / "vocals_raw" / "htdemucs"
OUT_DIR = PROJECT_ROOT / "training_outputs" / "arbor_tts" / "dataset"
WAVS_DIR = OUT_DIR / "wavs"
CSV_PATH = OUT_DIR / "metadata.csv"

TARGET_SR = 22050
MIN_DUR = 1.5
MAX_DUR = 11.5
MIN_SIM_CAN = 0.55
MIN_MARGIN = 0.25


def clean_tts_text(text: str) -> str:
    t = text.strip()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("…", "...")
    t = re.sub(r"\s+", " ", t)
    # 4+ tekrarlı uzatma harflerini kısalt (espeak/VITS hizalamasını bozmasın)
    t = re.sub(r"([a-zçğıöşüA-ZÇĞİÖŞÜ])\1{3,}", r"\1\1", t)
    return t.strip()


def is_valid_text(text: str) -> bool:
    if len(text) < 8 or len(text) > 260:
        return False
    if "[" in text or "]" in text or "http" in text.lower():
        return False
    # En az 2 harfli 2 kelime olsun
    words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", text)
    if len(words) < 2:
        return False
    return True


def main() -> int:
    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    # Eski kesitleri temizle
    for old in WAVS_DIR.glob("*.wav"):
        old.unlink()

    rows: list[str] = []
    idx = 0
    total_dur = 0.0
    skipped_rms = 0
    skipped_txt = 0

    for seg_file in sorted(SEGMENTS_DIR.glob("*_segments.jsonl")):
        vid = seg_file.name.replace("_segments.jsonl", "")
        voc_path = DEMUCS_DIR / vid / "vocals.wav"
        if not voc_path.exists():
            print(f"[ATLANDI] Vokal bulunamadı: {voc_path}")
            continue

        print(f"[YÜKLENİYOR] {vid} ({voc_path.stat().st_size / 1e6:.1f} MB)...", flush=True)
        audio, orig_sr = sf.read(str(voc_path), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        total_len = len(audio)

        vid_kept = 0
        vid_dur = 0.0
        for line in seg_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("speaker") != "CANGPT" or obj.get("overlap"):
                continue
            sim_can = float(obj.get("sim_can") or 0.0)
            sim_str = float(obj.get("sim_str") or 0.0)
            if sim_can < MIN_SIM_CAN or (sim_can - sim_str) < MIN_MARGIN:
                continue

            start = float(obj["start"])
            end = float(obj["end"])
            dur = end - start
            if not (MIN_DUR <= dur <= MAX_DUR):
                continue

            txt = clean_tts_text(obj.get("text") or "")
            if not is_valid_text(txt):
                skipped_txt += 1
                continue

            # Ufak nefes payı ile 44.1kHz kesit al
            s_i = max(0, int((start - 0.03) * orig_sr))
            e_i = min(total_len, int((end + 0.05) * orig_sr))
            chunk = audio[s_i:e_i]
            if len(chunk) < int(MIN_DUR * orig_sr * 0.8):
                continue

            # 22050 Hz yüksek kaliteli yeniden örnekleme
            if orig_sr != TARGET_SR:
                chunk = librosa.resample(chunk, orig_sr=orig_sr, target_sr=TARGET_SR, res_type="soxr_hq")

            # Baş/son ölü sessizliği nazikçe kırp (+45ms pay bırak)
            trimmed, _ = librosa.effects.trim(chunk, top_db=36)
            if len(trimmed) < int(1.2 * TARGET_SR):
                skipped_rms += 1
                continue
            pad = np.zeros(int(0.045 * TARGET_SR), dtype=np.float32)
            chunk = np.concatenate([pad, trimmed, pad])

            # RMS ve tepe normalizasyonu (-1.5 dBFS -> 0.84)
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            peak = float(np.max(np.abs(chunk)))
            if rms < 0.008 or peak < 0.03:
                skipped_rms += 1
                continue
            chunk = (chunk / max(peak, 1e-6)) * 0.84

            # Konuşma hızı tutarlılığı kontrolü (aşırı uzun/kısa hizalama hatası önleme)
            actual_dur = len(chunk) / TARGET_SR
            cps = len(txt) / max(actual_dur, 0.1)
            if not (6.0 <= cps <= 28.0):
                skipped_txt += 1
                continue

            idx += 1
            fname = f"arbor_{idx:04d}.wav"
            sf.write(str(WAVS_DIR / fname), chunk, TARGET_SR, subtype="PCM_16")
            rows.append(f"{fname}|{txt}")
            total_dur += actual_dur
            vid_kept += 1
            vid_dur += actual_dur

        print(f"  -> {vid}: {vid_kept} saf kesit ({vid_dur / 60:.1f} dk)", flush=True)

    CSV_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(
        f"\n[VERİ SETİ HAZIR] {len(rows)} kesit | Toplam: {total_dur / 60:.1f} dk ({TARGET_SR} Hz mono PCM_16)\n"
        f"  Elenen: metin/hız={skipped_txt}, sessiz/boş={skipped_rms}\n"
        f"  CSV   : {CSV_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
