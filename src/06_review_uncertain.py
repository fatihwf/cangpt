#!/usr/bin/env python3
"""06_review_uncertain.py — Emin olunmayan segmentleri manuel inceleyip diyalogları yeniden üretir.

Kullanım:
    # İnteraktif terminal incelemesi (ses klibini dinle + 1/2/3 ile etiketle):
    python src/06_review_uncertain.py --stem G_mVmi7ryV0

    # Kararları toplu uygulayıp *_segments.jsonl ve *_dialogues.jsonl dosyalarını güncelle:
    python src/06_review_uncertain.py --stem G_mVmi7ryV0 --apply "1=STREAMER,2=CANGPT,3=OTHER"

    # Yalnızca bekleyen inceleme listesini özetle:
    python src/06_review_uncertain.py --stem G_mVmi7ryV0 --list
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
VIDEOS_CONFIG_PATH = PROJECT_ROOT / "videos.json"

VALID_DECISIONS = {
    "1": "CANGPT",
    "c": "CANGPT",
    "can": "CANGPT",
    "cangpt": "CANGPT",
    "2": "STREAMER",
    "y": "STREAMER",
    "s": "STREAMER",
    "streamer": "STREAMER",
    "yayinci": "STREAMER",
    "3": "OTHER",
    "o": "OTHER",
    "other": "OTHER",
    "at": "OTHER",
    "drop": "OTHER",
}


def _load_mine_module() -> Any:
    mine_path = Path(__file__).resolve().parent / "04_mine_audio.py"
    spec = importlib.util.spec_from_file_location("mine_audio", mine_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"04_mine_audio.py yüklenemedi: {mine_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {path}")
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def normalize_decision(raw: str) -> str:
    key = raw.strip().lower()
    if key not in VALID_DECISIONS:
        raise ValueError(
            f"Geçersiz karar: {raw!r}. Kabul edilenler: CANGPT (1), STREAMER (2), OTHER (3)."
        )
    return VALID_DECISIONS[key]


def apply_decisions_and_rebuild(
    stem: str,
    output_dir: Path,
    config_path: Path,
    session_gap_sec: float = 45.0,
) -> tuple[int, int]:
    """review_queue içindeki kararları segments.jsonl'a işler ve dialogues.jsonl'ı yeniden üretir."""
    segments_path = output_dir / f"{stem}_segments.jsonl"
    dialogues_path = output_dir / f"{stem}_dialogues.jsonl"
    review_path = output_dir / f"{stem}_review_queue.jsonl"

    segments = read_jsonl(segments_path)
    queue = read_jsonl(review_path)

    updated = 0
    for item in queue:
        dec = item.get("decision")
        if not dec:
            continue
        idx = int(item["segment_idx"])
        if 0 <= idx < len(segments):
            if segments[idx]["speaker"] != dec:
                segments[idx]["speaker"] = dec
                updated += 1
            segments[idx]["manual_reviewed"] = True

    mine = _load_mine_module()
    prepend_msgs = mine.load_prepend_messages(config_path, stem)
    dialogues = mine.build_dialogues(
        segments=segments,
        prepend_messages=prepend_msgs,
        session_gap_sec=session_gap_sec,
    )

    write_jsonl(segments_path, segments)
    write_jsonl(dialogues_path, dialogues)
    write_jsonl(review_path, queue)

    total_msgs = sum(len(d["messages"]) for d in dialogues)
    return updated, total_msgs


def interactive_review(stem: str, output_dir: Path) -> bool:
    """Terminalde her emin olunmayan parçayı tek tek kullanıcıya sorar."""
    review_path = output_dir / f"{stem}_review_queue.jsonl"
    queue = read_jsonl(review_path)
    pending = [q for q in queue if not q.get("decision")]

    if not pending:
        print(f"[BİLGİ] {stem} için bekleyen manuel inceleme kaydı yok.")
        return False

    print(
        f"\n=== Manuel İnceleme: {stem} ({len(pending)} bekleyen kayıt) ===\n"
        "Komutlar: [1]=CanGPT | [2]=Yayıncı | [3]=At(OTHER) | [p]=Sesi Çal | [Enter]=Geç | [q]=Kaydet & Çık\n"
    )
    changed = False
    for item in pending:
        rid = item["review_id"]
        print(
            f"\n--- #{rid} | {item['start']:.1f}s - {item['end']:.1f}s ({item['duration']:.1f}s) ---\n"
            f"  Tahmin : {item['auto_speaker']} (sim_can={item['sim_can']}, sim_str={item['sim_str']}, overlap={item['overlap']})\n"
            f"  Sebep  : {', '.join(item.get('reasons', []))}\n"
            f"  Metin  : \"{item['text']}\"\n"
            f"  Ses    : {item.get('clip_path')}"
        )
        while True:
            ans = input("Karar [1=CanGPT, 2=Yayıncı, 3=At, p=Dinle, Enter=Geç, q=Çık]: ").strip().lower()
            if ans == "p":
                clip = item.get("clip_path")
                if clip and Path(clip).exists():
                    os.startfile(clip)  # Windows varsayılan oynatıcı
                else:
                    print("  [UYARI] Ses klibi bulunamadı.")
                continue
            if ans == "":
                break
            if ans == "q":
                write_jsonl(review_path, queue)
                return changed
            try:
                item["decision"] = normalize_decision(ans)
                changed = True
                print(f"  -> Kaydedildi: {item['decision']}")
                break
            except ValueError as exc:
                print(f"  {exc}")

    write_jsonl(review_path, queue)
    return changed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emin olunmayan segmentleri manuel inceleyip diyalog JSONL'ını günceller."
    )
    parser.add_argument("--stem", required=True, help="Dosya kökü (örn. G_mVmi7ryV0)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=VIDEOS_CONFIG_PATH)
    parser.add_argument(
        "--list",
        action="store_true",
        help="Bekleyen inceleme kayıtlarını listeler ve çıkar.",
    )
    parser.add_argument(
        "--apply",
        type=str,
        default=None,
        help='Toplu karar uygula (örn. "1=STREAMER,2=CANGPT,3=OTHER").',
    )
    parser.add_argument(
        "--session-gap-sec",
        type=float,
        default=45.0,
        help="Diyalog oturumu bölme eşiği (varsayılan: 45.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    review_path = args.output_dir / f"{args.stem}_review_queue.jsonl"
    try:
        queue = read_jsonl(review_path)
    except Exception as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1

    if args.list:
        print(f"=== İnceleme Kuyruğu: {args.stem} (toplam {len(queue)} kayıt) ===")
        for item in queue:
            status = item.get("decision") or "BEKLİYOR"
            print(
                f"  #{item['review_id']:02d} [{status:<8}] {item['start']:6.1f}s-{item['end']:6.1f}s | "
                f"auto={item['auto_speaker']:<8} can={str(item['sim_can']):<6} str={str(item['sim_str']):<6} "
                f"({','.join(item['reasons'])}) | \"{item['text'][:85]}\""
            )
        return 0

    if args.apply:
        by_id = {int(item["review_id"]): item for item in queue}
        for pair in args.apply.split(","):
            pair = pair.strip()
            if not pair:
                continue
            rid_str, dec_str = pair.split("=", 1)
            rid = int(rid_str.strip())
            if rid not in by_id:
                print(f"[UYARI] review_id #{rid} bulunamadı, atlandı.", file=sys.stderr)
                continue
            by_id[rid]["decision"] = normalize_decision(dec_str)
        write_jsonl(review_path, queue)
        updated, total_msgs = apply_decisions_and_rebuild(
            args.stem, args.output_dir, args.config, args.session_gap_sec
        )
        print(
            f"[TAMAMLANDI] {updated} segment etiketi güncellendi; "
            f"{args.stem}_dialogues.jsonl yeniden üretildi (toplam {total_msgs} mesaj)."
        )
        return 0

    changed = interactive_review(args.stem, args.output_dir)
    if changed:
        updated, total_msgs = apply_decisions_and_rebuild(
            args.stem, args.output_dir, args.config, args.session_gap_sec
        )
        print(
            f"\n[TAMAMLANDI] {updated} segment etiketi güncellendi; "
            f"{args.stem}_dialogues.jsonl yeniden üretildi (toplam {total_msgs} mesaj)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
