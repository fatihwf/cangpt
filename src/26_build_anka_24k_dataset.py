#!/usr/bin/env python3
"""26_build_anka_24k_dataset.py — 44.1kHz Demucs vokallerinden Anka-TTS LoRA için 24kHz saf Arbor veri seti üretir.

Özellikler:
  - Doğrudan 44.1kHz Demucs vokallerinden soxr_hq ile 24,000 Hz (Anka-TTS yerel örnekleme hızı)
  - Sıkı test izolasyonu: referans (472-480s) ve hedef test (570-578s) kesitleri eğitimden HARİÇ tutulur!
  - Virgül/nokta ritmini öğrenmesi için 2.0s – 14.0s arası doğal cümleler korunur.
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
OUT_DIR = PROJECT_ROOT / "training_outputs" / "anka_lora" / "dataset_24k"
WAVS_DIR = OUT_DIR / "wavs"
MANIFEST_PATH = OUT_DIR / "manifest.jsonl"

TARGET_SR = 24000
MIN_DUR = 2.0
MAX_DUR = 14.0
MIN_SIM_CAN = 0.55
MIN_MARGIN = 0.25

# Test ve referans klibi kesinlikle eğitim dışı bırak (0 veri sızıntısı!)
HOLDOUT_RANGES = {
    "_R-wb0OkiOE": [
        (468.0, 485.0),  # ref_arbor_44k.wav
        (566.0, 582.0),  # target_arbor_44k.wav (arbor_0464)
        (916.0, 932.0),  # ref_tok.wav
    ],
}


def is_holdout(vid: str, start: float, end: float) -> bool:
    for hs, he in HOLDOUT_RANGES.get(vid, []):
        if not (end < hs or start > he):
            return True
    return False


def clean_text(text: str) -> str:
    t = text.strip()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("…", "...")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"([a-zçğıöşüA-ZÇĞİÖŞÜ])\1{3,}", r"\1\1", t)
    return t.strip()


def is_valid_text(text: str) -> bool:
    if len(text) < 10 or len(text) > 300:
        return False
    if "[" in text or "]" in text or "http" in text.lower():
        return False
    words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", text)
    return len(words) >= 3


def main() -> int:
    from anka.tts import normalize as anka_normalize

    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    for old in WAVS_DIR.glob("*.wav"):
        old.unlink()

    rows: list[dict] = []
    idx = 0
    total_dur = 0.0
    held_out = 0

    for seg_file in sorted(SEGMENTS_DIR.glob("*_segments.jsonl")):
        vid = seg_file.name.replace("_segments.jsonl", "")
        voc_path = DEMUCS_DIR / vid / "vocals.wav"
        if not voc_path.exists():
            continue

        print(f"[YÜKLENİYOR] {vid}...", flush=True)
        audio, orig_sr = sf.read(str(voc_path), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        total_len = len(audio)

        vid_n, vid_d = 0, 0.0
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

            start, end = float(obj["start"]), float(obj["end"])
            if is_holdout(vid, start, end):
                held_out += 1
                continue
            dur = end - start
            if not (MIN_DUR <= dur <= MAX_DUR):
                continue

            txt = clean_text(obj.get("text") or "")
            if not is_valid_text(txt):
                continue
            norm_txt = anka_normalize(txt).strip()
            if not norm_txt:
                continue

            s_i = max(0, int((start - 0.03) * orig_sr))
            e_i = min(total_len, int((end + 0.05) * orig_sr))
            chunk = audio[s_i:e_i]
            if orig_sr != TARGET_SR:
                chunk = librosa.resample(chunk, orig_sr=orig_sr, target_sr=TARGET_SR, res_type="soxr_hq")

            trimmed, _ = librosa.effects.trim(chunk, top_db=36)
            if len(trimmed) < int(1.6 * TARGET_SR):
                continue
            pad = np.zeros(int(0.05 * TARGET_SR), dtype=np.float32)
            chunk = np.concatenate([pad, trimmed, pad])

            rms = float(np.sqrt(np.mean(chunk ** 2)))
            peak = float(np.max(np.abs(chunk)))
            if rms < 0.008 or peak < 0.03:
                continue
            chunk = (chunk / max(peak, 1e-6)) * 0.85

            actual_dur = len(chunk) / TARGET_SR
            cps = len(norm_txt) / max(actual_dur, 0.1)
            if not (6.0 <= cps <= 26.0):
                continue

            idx += 1
            fname = f"arbor24k_{idx:04d}.wav"
            sf.write(str(WAVS_DIR / fname), chunk, TARGET_SR, subtype="PCM_16")
            rows.append({
                "wav": fname,
                "text": norm_txt,
                "dur": round(actual_dur, 3),
                "vid": vid,
                "sim_can": round(sim_can, 3),
            })
            total_dur += actual_dur
            vid_n += 1
            vid_d += actual_dur

        print(f"  -> {vid}: {vid_n} kesit ({vid_d / 60:.1f} dk)", flush=True)

    MANIFEST_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(
        f"\n[24kHz VERİ SETİ HAZIR] {len(rows)} kesit | Toplam: {total_dur / 60:.1f} dk | Holdout (test dışı): {held_out}\n"
        f"  Manifest: {MANIFEST_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
