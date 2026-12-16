#!/usr/bin/env python3
"""02_separate_vocals.py — Demucs htdemucs ile vokal ayrıştırır ve 16 kHz mono WAV üretir.

Kullanım:
    python src/02_separate_vocals.py --video-id 25a5sOCzMz0 --pilot-minutes 10
    python src/02_separate_vocals.py --video-id G_mVmi7ryV0
    python src/02_separate_vocals.py  # raw_audio/ içindeki tüm WAV dosyaları
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_AUDIO_DIR = PROJECT_ROOT / "raw_audio"
VOCALS_RAW_DIR = PROJECT_ROOT / "vocals_raw"
VOCALS_16K_DIR = PROJECT_ROOT / "vocals_16k"
VIDEOS_CONFIG_PATH = PROJECT_ROOT / "videos.json"


def parse_timestamp_to_seconds(ts: str | None) -> float | None:
    """HH:MM:SS, MM:SS veya saniye string'ini saniyeye çevirir."""
    if ts is None:
        return None
    raw = ts.strip().replace(",", ".")
    if not raw:
        return None
    parts = raw.split(":")
    if len(parts) == 3:
        return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    if len(parts) == 2:
        return float(parts[0]) * 60.0 + float(parts[1])
    if len(parts) == 1:
        return float(parts[0])
    raise ValueError(f"Geçersiz zaman damgası: {ts!r}")


def load_video_ranges(config_path: Path) -> dict[str, dict[str, Any]]:
    """videos.json içindeki video bazlı başlangıç/bitiş aralıklarını yükler."""
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    mapping: dict[str, dict[str, Any]] = {}
    for entry in data.get("videos", []):
        vid = entry.get("video_id")
        if vid:
            mapping[vid] = entry
    return mapping


def trim_wav_ffmpeg(
    src_wav: Path,
    dst_wav: Path,
    start_sec: float | None = None,
    end_sec: float | None = None,
    duration_sec: float | None = None,
) -> Path:
    """ffmpeg ile kayıpsız WAV kesimi yapar."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(src_wav)])

    effective_duration: float | None = None
    if end_sec is not None:
        base = start_sec or 0.0
        if end_sec <= base:
            raise ValueError(f"Bitiş ({end_sec}s) başlangıçtan ({base}s) küçük veya eşit.")
        effective_duration = end_sec - base
    if duration_sec is not None:
        effective_duration = (
            min(effective_duration, duration_sec)
            if effective_duration is not None
            else duration_sec
        )
    if effective_duration is not None:
        cmd.extend(["-t", f"{effective_duration:.3f}"])

    cmd.extend(["-c:a", "pcm_s16le", str(dst_wav)])
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg kesim hatası (kod {res.returncode}) -> {src_wav}")
    return dst_wav


def convert_to_16k_mono(src_wav: Path, dst_wav: Path, max_seconds: float | None = None) -> Path:
    """Demucs vocals.wav çıktısını 16 kHz mono PCM16 WAV formatına dönüştürür."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_wav)]
    if max_seconds is not None:
        cmd.extend(["-t", f"{max_seconds:.3f}"])
    cmd.extend(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst_wav)])

    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg 16kHz mono dönüşüm hatası (kod {res.returncode}) -> {src_wav}")
    return dst_wav


def run_demucs(input_wav: Path, vocals_raw_dir: Path, device: str | None = None) -> Path:
    """Demucs htdemucs two-stems=vocals çalıştırır ve vocals.wav yolunu döndürür."""
    vocals_raw_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-n",
        "htdemucs",
        "-o",
        str(vocals_raw_dir),
    ]
    if device:
        cmd.extend(["-d", device])
    cmd.append(str(input_wav))

    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Demucs hatası (kod {res.returncode}) -> {input_wav}")

    expected = vocals_raw_dir / "htdemucs" / input_wav.stem / "vocals.wav"
    if not expected.exists():
        raise FileNotFoundError(f"Demucs vokal çıktısı bulunamadı: {expected}")
    return expected


def process_single_video(
    raw_wav: Path,
    vocals_raw_dir: Path,
    vocals_16k_dir: Path,
    pilot_minutes: float | None,
    video_meta: dict[str, Any] | None,
    device: str | None,
    force: bool,
) -> Path:
    """Tek bir ham WAV dosyasını (gerekirse kesip) Demucs + 16kHz mono hattından geçirir."""
    video_id = raw_wav.stem
    is_pilot = pilot_minutes is not None and pilot_minutes > 0
    out_name = f"{video_id}_pilot.wav" if is_pilot else f"{video_id}.wav"
    out_16k = vocals_16k_dir / out_name

    if out_16k.exists() and not force:
        tqdm.write(f"[ATLANDI] Zaten mevcut: {out_16k}")
        return out_16k

    start_sec = parse_timestamp_to_seconds(video_meta.get("start")) if video_meta else None
    end_sec = parse_timestamp_to_seconds(video_meta.get("end")) if video_meta else None
    pilot_sec = pilot_minutes * 60.0 if is_pilot else None

    # Eğer tam Demucs vokal çıktısı zaten varsa ve özel kesim yoksa yeniden Demucs çalıştırma
    existing_full_vocals = vocals_raw_dir / "htdemucs" / video_id / "vocals.wav"
    if (
        existing_full_vocals.exists()
        and not force
        and start_sec is None
        and end_sec is None
    ):
        tqdm.write(f"[BİLGİ] Mevcut Demucs çıktısı kullanılıyor: {existing_full_vocals}")
        return convert_to_16k_mono(existing_full_vocals, out_16k, max_seconds=pilot_sec)

    needs_pre_trim = (start_sec is not None) or (end_sec is not None) or (pilot_sec is not None)
    if needs_pre_trim:
        stem_label = f"{video_id}_pilot" if is_pilot else video_id
        with tempfile.TemporaryDirectory(prefix="cangpt_trim_") as tmp_dir:
            trimmed_wav = Path(tmp_dir) / f"{stem_label}.wav"
            tqdm.write(
                f"[KESİM] {video_id} -> start={start_sec}s, end={end_sec}s, pilot={pilot_sec}s"
            )
            trim_wav_ffmpeg(
                raw_wav,
                trimmed_wav,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_sec=pilot_sec,
            )
            vocals_wav = run_demucs(trimmed_wav, vocals_raw_dir, device=device)
            return convert_to_16k_mono(vocals_wav, out_16k)

    vocals_wav = run_demucs(raw_wav, vocals_raw_dir, device=device)
    return convert_to_16k_mono(vocals_wav, out_16k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demucs htdemucs ile vokalleri ayrıştırır ve 16 kHz mono WAV kaydeder."
    )
    parser.add_argument(
        "--video-id",
        type=str,
        default=None,
        help="Yalnızca belirtilen video_id işlenir (örn. 25a5sOCzMz0).",
    )
    parser.add_argument(
        "--pilot-minutes",
        type=float,
        default=None,
        help="Yalnızca ilk N dakikayı işleyip vocals_16k/<video_id>_pilot.wav üretir.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_AUDIO_DIR,
        help="Ham WAV klasörü (varsayılan: raw_audio/)",
    )
    parser.add_argument(
        "--vocals-raw-dir",
        type=Path,
        default=VOCALS_RAW_DIR,
        help="Demucs ham çıktı klasörü (varsayılan: vocals_raw/)",
    )
    parser.add_argument(
        "--vocals-16k-dir",
        type=Path,
        default=VOCALS_16K_DIR,
        help="16 kHz mono çıktı klasörü (varsayılan: vocals_16k/)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=VIDEOS_CONFIG_PATH,
        help="Video bazlı aralık yapılandırması (varsayılan: videos.json)",
    )
    parser.add_argument(
        "--ignore-config",
        action="store_true",
        help="videos.json içindeki start/end kesim aralıklarını yoksayar.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Demucs cihazı (varsayılan: otomatik cuda/cpu, örn. cuda veya cpu).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut çıktılar olsa bile yeniden çalıştırır.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if shutil.which("ffmpeg") is None:
        print("[HATA] ffmpeg sistem PATH içinde bulunamadı.", file=sys.stderr)
        return 1

    if args.video_id:
        candidate = args.raw_dir / f"{args.video_id}.wav"
        if not candidate.exists():
            print(f"[HATA] Ham ses dosyası bulunamadı: {candidate}", file=sys.stderr)
            return 1
        wav_files = [candidate]
    else:
        wav_files = sorted(args.raw_dir.glob("*.wav"))
        if not wav_files:
            print(f"[UYARI] {args.raw_dir} içinde .wav dosyası bulunamadı.", file=sys.stderr)
            return 1

    video_ranges = {} if args.ignore_config else load_video_ranges(args.config)
    failed: list[tuple[str, str]] = []

    pbar = tqdm(wav_files, desc="Vokal Ayrıştırma (Demucs)", unit="dosya")
    for raw_wav in pbar:
        vid = raw_wav.stem
        pbar.set_postfix_str(vid)
        try:
            out_path = process_single_video(
                raw_wav=raw_wav,
                vocals_raw_dir=args.vocals_raw_dir,
                vocals_16k_dir=args.vocals_16k_dir,
                pilot_minutes=args.pilot_minutes,
                video_meta=video_ranges.get(vid),
                device=args.device,
                force=args.force,
            )
            tqdm.write(f"[TAMAMLANDI] {out_path}")
        except Exception as exc:
            tqdm.write(f"[HATA] {vid}: {exc}")
            failed.append((vid, str(exc)))

    if failed:
        print(f"\nHatalı dosyalar ({len(failed)}):", file=sys.stderr)
        for vid, err in failed:
            print(f"  - {vid}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
