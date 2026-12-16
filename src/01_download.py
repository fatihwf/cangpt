#!/usr/bin/env python3
"""01_download.py — YouTube yayın kayıtlarını kayıpsız WAV olarak indirir.

Kullanım:
    python src/01_download.py                          # urls.txt içindeki tüm linkler
    python src/01_download.py --video-id 25a5sOCzMz0   # Yalnızca tek pilot video
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URLS_FILE = PROJECT_ROOT / "urls.txt"
RAW_AUDIO_DIR = PROJECT_ROOT / "raw_audio"


def extract_video_id(url: str) -> str:
    """YouTube URL'sinden 11 karakterlik video_id bilgisini çıkarır."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()

    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
        if vid:
            return vid

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"live", "shorts", "embed", "v"}:
            return parts[1]

    match = re.search(r"(?:v=|/)([A-Za-z0-9_-]{11})(?:[&?/]|$)", url)
    if match:
        return match.group(1)

    raise ValueError(f"YouTube video ID ayrıştırılamadı: {url}")


def read_urls(urls_path: Path) -> list[str]:
    """urls.txt dosyasını UTF-8 olarak okur; boş satır ve # yorumlarını atlar."""
    if not urls_path.exists():
        raise FileNotFoundError(f"URL listesi bulunamadı: {urls_path}")

    urls: list[str] = []
    with urls_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            # Satırda URL sonrası not varsa ilk boşluğa kadar al
            url = line.split()[0]
            urls.append(url)
    return urls


def download_audio(
    url: str,
    video_id: str,
    output_dir: Path,
    force: bool = False,
    cookies_from_browser: str | None = None,
    cookies_file: Path | None = None,
) -> Path:
    """Tek bir YouTube videosunu kayıpsız WAV olarak indirir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_wav = output_dir / f"{video_id}.wav"

    if target_wav.exists() and not force:
        return target_wav

    output_template = str(output_dir / "%(id)s.%(ext)s")
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "--no-playlist",
    ]
    if shutil.which("node"):
        cmd.extend(["--js-runtimes", "node", "--remote-components", "ejs:github"])
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    elif cookies_file:
        cmd.extend(["--cookies", str(cookies_file)])
    cmd.extend(["-o", output_template, url])

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp hatası (kod {result.returncode}) -> {url}")

    if not target_wav.exists():
        raise FileNotFoundError(
            f"İndirme tamamlandı görünüyor ancak beklenen WAV bulunamadı: {target_wav}"
        )
    return target_wav


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="urls.txt içindeki YouTube kayıtlarını kayıpsız WAV olarak indirir."
    )
    parser.add_argument(
        "--urls",
        type=Path,
        default=DEFAULT_URLS_FILE,
        help="YouTube linklerini içeren dosya (varsayılan: urls.txt)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RAW_AUDIO_DIR,
        help="WAV çıktı klasörü (varsayılan: raw_audio/)",
    )
    parser.add_argument(
        "--video-id",
        type=str,
        default=None,
        help="Yalnızca belirtilen video_id indirilir (pilot test için önerilir).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut WAV dosyalarının üzerine tekrar indirir.",
    )
    parser.add_argument(
        "--cookies-from-browser",
        type=str,
        default=None,
        help="Yaş kısıtlamalı videolar için tarayıcı çerezi (örn. chrome, edge, firefox).",
    )
    parser.add_argument(
        "--cookies",
        type=Path,
        default=None,
        help="Yaş kısıtlamalı videolar için Netscape cookies.txt dosya yolu.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    urls = read_urls(args.urls)
    if not urls:
        print(f"[UYARI] {args.urls} içinde indirilecek URL bulunamadı.", file=sys.stderr)
        return 1

    items: list[tuple[str, str]] = []
    for url in urls:
        vid = extract_video_id(url)
        if args.video_id and vid != args.video_id:
            continue
        items.append((vid, url))

    if not items:
        print(
            f"[HATA] --video-id={args.video_id} değeri {args.urls} içinde bulunamadı.",
            file=sys.stderr,
        )
        return 1

    downloaded = 0
    skipped = 0
    failed: list[tuple[str, str]] = []

    pbar = tqdm(items, desc="Ses İndirme (yt-dlp)", unit="video")
    for vid, url in pbar:
        pbar.set_postfix_str(vid)
        target_wav = args.output_dir / f"{vid}.wav"
        if target_wav.exists() and not args.force:
            tqdm.write(f"[ATLANDI] Zaten mevcut: {target_wav}")
            skipped += 1
            continue

        try:
            tqdm.write(f"[İNDİRİLİYOR] {vid} <- {url}")
            out_path = download_audio(
                url,
                vid,
                args.output_dir,
                force=args.force,
                cookies_from_browser=args.cookies_from_browser,
                cookies_file=args.cookies,
            )
            tqdm.write(f"[TAMAMLANDI] {out_path}")
            downloaded += 1
        except Exception as exc:
            tqdm.write(f"[HATA] {vid}: {exc}")
            failed.append((vid, str(exc)))

    print(
        f"\nÖzet -> İndirilen: {downloaded} | Atlanan: {skipped} | Hatalı: {len(failed)}"
    )
    if failed:
        for vid, err in failed:
            print(f"  - {vid}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
