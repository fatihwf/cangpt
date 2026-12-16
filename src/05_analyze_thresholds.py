#!/usr/bin/env python3
"""05_analyze_thresholds.py — Benzerlik dağılımlarını analiz eder ve gri bölge örnekleri çıkarır.

Kullanım:
    python src/05_analyze_thresholds.py --segments output/25a5sOCzMz0_pilot_segments.jsonl
    python src/05_analyze_thresholds.py --segments output/25a5sOCzMz0_pilot_segments.jsonl --audio vocals_16k/25a5sOCzMz0_pilot.wav
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOCALS_16K_DIR = PROJECT_ROOT / "vocals_16k"
GRAY_ZONE_DIR = PROJECT_ROOT / "output" / "gray_zone_samples"


def load_segments(segments_path: Path) -> list[dict[str, Any]]:
    """*_segments.jsonl dosyasını UTF-8 olarak okur."""
    if not segments_path.exists():
        raise FileNotFoundError(f"Segment dosyası bulunamadı: {segments_path}")

    records: list[dict[str, Any]] = []
    with segments_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Satır {line_no} geçersiz JSON: {exc}") from exc
    return records


def print_ascii_histogram(title: str, values: np.ndarray, bins: int = 12, width: int = 36) -> None:
    """Terminalde kompakt ASCII histogram ve yüzdelik dilimleri basar."""
    print(f"\n=== {title} (n={len(values)}) ===")
    if len(values) == 0:
        print("  (Veri yok)")
        return

    pcts = np.percentile(values, [5, 10, 25, 50, 75, 90, 95])
    print(
        f"  min={values.min():.3f} | p10={pcts[1]:.3f} | p25={pcts[2]:.3f} | "
        f"p50={pcts[3]:.3f} | p75={pcts[4]:.3f} | p90={pcts[5]:.3f} | max={values.max():.3f}"
    )

    edges = np.linspace(max(-0.2, float(values.min())), min(1.0, float(values.max()) + 1e-6), bins + 1)
    counts, _ = np.histogram(values, bins=edges)
    max_count = int(counts.max()) if len(counts) else 1

    for idx, count in enumerate(counts):
        lo, hi = edges[idx], edges[idx + 1]
        bar_len = int(round((count / max(max_count, 1)) * width))
        bar = "#" * bar_len
        print(f"  [{lo:5.2f}, {hi:5.2f}) | {bar:<{width}} | {count:4d}")


def print_speaker_summary(segments: list[dict[str, Any]]) -> None:
    """Konuşmacı dağılımı ve süre özetini basar."""
    stats: dict[str, dict[str, float]] = {}
    overlaps = 0
    for seg in segments:
        spk = str(seg.get("speaker", "UNKNOWN"))
        dur = max(0.0, float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)))
        if spk not in stats:
            stats[spk] = {"count": 0, "duration": 0.0}
        stats[spk]["count"] += 1
        stats[spk]["duration"] += dur
        if seg.get("overlap"):
            overlaps += 1

    print("\n=== Konuşmacı Özeti ===")
    for spk in ("CANGPT", "STREAMER", "OTHER"):
        if spk in stats:
            c = int(stats[spk]["count"])
            d = stats[spk]["duration"]
            print(f"  {spk:<10}: {c:4d} segment | {d:7.1f} sn ({d / 60.0:.2f} dk)")
    for spk, val in stats.items():
        if spk not in {"CANGPT", "STREAMER", "OTHER"}:
            print(f"  {spk:<10}: {int(val['count']):4d} segment | {val['duration']:7.1f} sn")
    print(f"  Overlap   : {overlaps:4d} segment")


def print_threshold_sweep(scored: list[dict[str, Any]]) -> None:
    """Farklı (tau_can, tau_str) çiftlerinin etkisini özet tablo olarak gösterir."""
    if not scored:
        return
    print("\n=== Eşik Duyarlılık Tablosu (Skorlanmış Segmentler) ===")
    print(f"  {'tau_can':>7} {'tau_str':>7} | {'CANGPT':>7} {'STREAMER':>9} {'OTHER':>7}")
    print("  " + "-" * 45)
    for tau_can in (0.50, 0.55, 0.60, 0.65):
        for tau_str in (0.40, 0.45, 0.50):
            n_can = n_str = n_oth = 0
            for seg in scored:
                sc = float(seg["sim_can"])
                ss = float(seg["sim_str"])
                if sc >= tau_can and sc > ss:
                    n_can += 1
                elif ss >= tau_str:
                    n_str += 1
                else:
                    n_oth += 1
            print(f"  {tau_can:7.2f} {tau_str:7.2f} | {n_can:7d} {n_str:9d} {n_oth:7d}")


def infer_audio_path(segments_path: Path) -> Path | None:
    """output/<stem>_segments.jsonl adından vocals_16k/<stem>.wav yolunu tahmin eder."""
    stem = segments_path.stem
    if stem.endswith("_segments"):
        stem = stem[: -len("_segments")]
    candidate = VOCALS_16K_DIR / f"{stem}.wav"
    return candidate if candidate.exists() else None


def extract_gray_zone_samples(
    segments: list[dict[str, Any]],
    audio_path: Path,
    out_dir: Path,
    gray_min: float,
    gray_max: float,
    max_samples: int,
) -> list[dict[str, Any]]:
    """[gray_min, gray_max] gri bölgesindeki en fazla max_samples segmenti WAV olarak keser."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg sistem PATH içinde bulunamadı.")

    midpoint = (gray_min + gray_max) / 2.0
    candidates: list[tuple[float, dict[str, Any]]] = []
    for seg in segments:
        sc = seg.get("sim_can")
        ss = seg.get("sim_str")
        if sc is None or ss is None:
            continue
        sc_f, ss_f = float(sc), float(ss)
        in_gray = (gray_min <= sc_f <= gray_max) or (gray_min <= ss_f <= gray_max)
        if not in_gray:
            continue
        dur = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))
        if dur < 0.8:
            continue
        # Karar sınırına en yakın ve en belirsiz örnekleri öne çıkar
        uncertainty = min(abs(sc_f - midpoint), abs(ss_f - midpoint))
        candidates.append((uncertainty, seg))

    candidates.sort(key=lambda item: item[0])
    selected = [seg for _, seg in candidates[:max_samples]]

    out_dir.mkdir(parents=True, exist_ok=True)
    # Eski gri bölge WAV dosyalarını temizle ki karışmasın
    for old_wav in out_dir.glob("*.wav"):
        old_wav.unlink()

    manifest: list[dict[str, Any]] = []
    for idx, seg in enumerate(
        tqdm(selected, desc="Gri Bölge Kesimi", unit="örnek"), start=1
    ):
        start = float(seg["start"])
        end = float(seg["end"])
        dur = max(0.1, end - start)
        spk = str(seg.get("speaker", "OTHER"))
        sc = float(seg["sim_can"])
        ss = float(seg["sim_str"])

        filename = f"{idx:02d}_{spk}_can{sc:.2f}_str{ss:.2f}_{start:.1f}s-{end:.1f}s.wav"
        dst_wav = out_dir / filename

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(audio_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            tqdm.write(f"[UYARI] Örnek kesilemedi: {filename}")
            continue

        manifest.append(
            {
                "file": filename,
                "start": start,
                "end": end,
                "speaker": spk,
                "sim_can": round(sc, 4),
                "sim_str": round(ss, 4),
                "overlap": bool(seg.get("overlap", False)),
                "text": seg.get("text", ""),
            }
        )

    manifest_path = out_dir / "gray_zone_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment benzerlik skorlarını analiz eder ve gri bölge örneklerini çıkarır."
    )
    parser.add_argument(
        "--segments",
        type=Path,
        required=True,
        help="Analiz edilecek *_segments.jsonl dosya yolu.",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Kaynak 16 kHz WAV yolu (verilmezse vocals_16k/<stem>.wav otomatik aranır).",
    )
    parser.add_argument(
        "--gray-min",
        type=float,
        default=0.42,
        help="Gri bölge alt sınırı (varsayılan: 0.42).",
    )
    parser.add_argument(
        "--gray-max",
        type=float,
        default=0.62,
        help="Gri bölge üst sınırı (varsayılan: 0.62).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=10,
        help="Çıkarılacak maksimum gri bölge ses örneği (varsayılan: 10).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=GRAY_ZONE_DIR,
        help="Gri bölge seslerinin kaydedileceği klasör (varsayılan: output/gray_zone_samples/).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        segments = load_segments(args.segments)
    except Exception as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1

    if not segments:
        print("[UYARI] Segment dosyası boş.", file=sys.stderr)
        return 1

    print_speaker_summary(segments)

    scored = [s for s in segments if s.get("sim_can") is not None and s.get("sim_str") is not None]
    sim_can_vals = np.array([float(s["sim_can"]) for s in scored], dtype=np.float32)
    sim_str_vals = np.array([float(s["sim_str"]) for s in scored], dtype=np.float32)

    print_ascii_histogram("sim_can Dağılımı (CanGPT Benzerliği)", sim_can_vals)
    print_ascii_histogram("sim_str Dağılımı (Yayıncı Benzerliği)", sim_str_vals)
    print_threshold_sweep(scored)

    audio_path = args.audio or infer_audio_path(args.segments)
    if audio_path is None or not audio_path.exists():
        print(
            f"\n[UYARI] Kaynak WAV bulunamadığı için gri bölge örnekleri kesilemedi. "
            f"--audio parametresi ile WAV yolunu belirtin."
        )
        return 0

    manifest = extract_gray_zone_samples(
        segments=segments,
        audio_path=audio_path,
        out_dir=args.out_dir,
        gray_min=args.gray_min,
        gray_max=args.gray_max,
        max_samples=args.max_samples,
    )
    print(
        f"\n[TAMAMLANDI] {len(manifest)} adet gri bölge örneği ({args.gray_min:.2f}–{args.gray_max:.2f}) "
        f"kaydedildi -> {args.out_dir}"
    )
    for item in manifest:
        preview = (item["text"][:65] + "...") if len(item["text"]) > 65 else item["text"]
        print(
            f"  - {item['file']} | can={item['sim_can']:.2f} str={item['sim_str']:.2f} | \"{preview}\""
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
