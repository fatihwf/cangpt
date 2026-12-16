#!/usr/bin/env python3
"""03_slice_anchor.py — 16 kHz mono vokal kaydından referans konuşmacı (anchor) kesiti çıkarır.

Kullanım:
    python src/03_slice_anchor.py --video-id 25a5sOCzMz0 --start 00:01:12 --end 00:01:30 --name cangpt
    python src/03_slice_anchor.py --video-id 25a5sOCzMz0 --start 00:00:25 --end 00:00:45 --name streamer_calm --pilot
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOCALS_16K_DIR = PROJECT_ROOT / "vocals_16k"
ANCHORS_DIR = PROJECT_ROOT / "anchors"
VALID_ANCHOR_NAMES = ("cangpt", "streamer_calm", "streamer_loud")


def parse_timestamp_to_seconds(ts: str) -> float:
    """HH:MM:SS, MM:SS veya saniye formatındaki zaman damgasını saniyeye çevirir."""
    raw = ts.strip().replace(",", ".")
    parts = raw.split(":")
    try:
        if len(parts) == 3:
            h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
            return h * 3600.0 + m * 60.0 + s
        if len(parts) == 2:
            m, s = float(parts[0]), float(parts[1])
            return m * 60.0 + s
        if len(parts) == 1:
            return float(parts[0])
    except ValueError as exc:
        raise ValueError(f"Geçersiz zaman formatı: {ts!r} (beklenen: HH:MM:SS)") from exc
    raise ValueError(f"Geçersiz zaman formatı: {ts!r} (beklenen: HH:MM:SS)")


def resolve_input_wav(video_id: str, use_pilot: bool) -> Path:
    """Kaynak vocals_16k WAV dosyasını bulur."""
    full_path = VOCALS_16K_DIR / f"{video_id}.wav"
    pilot_path = VOCALS_16K_DIR / f"{video_id}_pilot.wav"

    if use_pilot:
        if pilot_path.exists():
            return pilot_path
        raise FileNotFoundError(f"Pilot vokal dosyası bulunamadı: {pilot_path}")

    if full_path.exists():
        return full_path
    if pilot_path.exists():
        print(
            f"[BİLGİ] {full_path.name} bulunamadı; pilot dosyası kullanılıyor: {pilot_path.name}"
        )
        return pilot_path

    raise FileNotFoundError(
        f"Kaynak vokal dosyası bulunamadı: {full_path} (veya {pilot_path}). "
        "Önce src/02_separate_vocals.py çalıştırın."
    )


def slice_anchor(
    input_wav: Path,
    output_wav: Path,
    start_sec: float,
    end_sec: float,
) -> None:
    """ffmpeg ile 16 kHz mono PCM16 anchor WAV dosyası keser."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg sistem PATH içinde bulunamadı.")

    duration = end_sec - start_sec
    if duration <= 0:
        raise ValueError(
            f"Bitiş zamanı ({end_sec:.2f}s) başlangıç zamanından ({start_sec:.2f}s) büyük olmalıdır."
        )

    if duration < 3.0:
        print(
            f"[UYARI] Kesit süresi oldukça kısa ({duration:.2f} sn). "
            "Sağlam voiceprint için 10–30 sn saf konuşma önerilir."
        )

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(input_wav),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg anchor kesiminde hata oluştu (kod {result.returncode}).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="vocals_16k/<video_id>.wav dosyasından referans anchor kesiti üretir."
    )
    parser.add_argument("--video-id", required=True, help="Kaynak video ID (örn. 25a5sOCzMz0)")
    parser.add_argument("--start", required=True, help="Başlangıç zamanı (HH:MM:SS)")
    parser.add_argument("--end", required=True, help="Bitiş zamanı (HH:MM:SS)")
    parser.add_argument(
        "--name",
        required=True,
        choices=VALID_ANCHOR_NAMES,
        help="Anchor adı: cangpt | streamer_calm | streamer_loud",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Doğrudan vocals_16k/<video_id>_pilot.wav dosyasından kes.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        start_sec = parse_timestamp_to_seconds(args.start)
        end_sec = parse_timestamp_to_seconds(args.end)
        input_wav = resolve_input_wav(args.video_id, use_pilot=args.pilot)
        output_wav = ANCHORS_DIR / f"{args.name}.wav"

        slice_anchor(input_wav, output_wav, start_sec, end_sec)
        print(
            f"[TAMAMLANDI] Anchor kaydedildi: {output_wav} "
            f"({start_sec:.2f}s -> {end_sec:.2f}s, süre: {end_sec - start_sec:.2f}s)"
        )
        return 0
    except Exception as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
