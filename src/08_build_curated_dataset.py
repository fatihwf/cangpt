#!/usr/bin/env python3
"""08_build_curated_dataset.py — 5 videonun kürasyon dosyalarını doğrular ve Faz 1 eğitim setlerini üretir."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CURATED_DIR = PROJECT_ROOT / "data" / "curated"
PER_VIDEO_DIR = CURATED_DIR / "per_video"
SYSTEM_PROMPT_PATH = CURATED_DIR / "system_prompt.md"

VIDEO_ORDER = [
    "25a5sOCzMz0",
    "_R-wb0OkiOE",
    "5YoJ4TC2WPM",
    "W6GLKKe0E_U",
    "G_mVmi7ryV0",
]

FORBIDDEN_LEAKS = [
    "mesaj limitini doldurdun",
    "günlük limiti doldurdun",
    "sevgili youtube",
    "%60'ı takip etmiyor",
    "can cipiti",
    "john gbd",
    "can-jpt",
]


def validate_conversation(conv: dict[str, Any], vid: str, idx: int) -> None:
    msgs = conv.get("messages", [])
    if not msgs or len(msgs) < 2:
        raise ValueError(f"{vid} conv#{idx}: mesaj listesi boş veya çok kısa.")
    if msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
        raise ValueError(
            f"{vid} conv#{idx}: sohbet 'user' ile başlayıp 'assistant' ile bitmeli "
            f"(baş={msgs[0]['role']}, son={msgs[-1]['role']})."
        )
    expected = "user"
    for m_idx, m in enumerate(msgs):
        role = m.get("role")
        content = str(m.get("content", "")).strip()
        if role != expected:
            raise ValueError(f"{vid} conv#{idx} msg#{m_idx}: beklenen {expected}, gelen {role}.")
        if not content:
            raise ValueError(f"{vid} conv#{idx} msg#{m_idx}: boş içerik.")
        low = content.lower()
        for leak in FORBIDDEN_LEAKS:
            if leak in low:
                raise ValueError(f"{vid} conv#{idx} msg#{m_idx}: yasaklı kalıntı bulundu -> {leak!r}")
        expected = "assistant" if expected == "user" else "user"


def main() -> int:
    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()

    sft_with_sys: list[dict[str, Any]] = []
    sft_no_sys: list[dict[str, Any]] = []
    refusals: list[dict[str, Any]] = []
    all_uncertain: list[dict[str, Any]] = []
    per_video_stats: list[dict[str, Any]] = []

    for vid in VIDEO_ORDER:
        path = PER_VIDEO_DIR / f"{vid}_curated.json"
        if not path.exists():
            raise FileNotFoundError(f"Eksik kürasyon dosyası: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))

        convs = data.get("sft_conversations", [])
        refs = data.get("refusal_pairs", [])
        uncs = data.get("uncertain_items", [])

        vid_msgs = 0
        vid_words = 0
        vid_can_words = 0
        for idx, conv in enumerate(convs):
            validate_conversation(conv, vid, idx)
            clean_msgs = [
                {"role": m["role"], "content": str(m["content"]).strip()}
                for m in conv["messages"]
            ]
            vid_msgs += len(clean_msgs)
            vid_words += sum(len(m["content"].split()) for m in clean_msgs)
            vid_can_words += sum(
                len(m["content"].split()) for m in clean_msgs if m["role"] == "assistant"
            )

            sft_no_sys.append({"messages": clean_msgs})
            sft_with_sys.append(
                {"messages": [{"role": "system", "content": system_prompt}, *clean_msgs]}
            )

        for r in refs:
            refusals.append(
                {
                    "video_id": vid,
                    "prompt": str(r["prompt"]).strip(),
                    "refusal": str(r["refusal"]).strip(),
                }
            )

        for u in uncs:
            all_uncertain.append({"video_id": vid, **u})

        per_video_stats.append(
            {
                "video_id": vid,
                "conversations": len(convs),
                "messages": vid_msgs,
                "turns": vid_msgs // 2,
                "words": vid_words,
                "can_words": vid_can_words,
                "refusals": len(refs),
                "uncertain": len(uncs),
                "summary": data.get("summary", ""),
            }
        )

    # Çıktıları yaz
    def write_jsonl(p: Path, items: list[dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write_jsonl(CURATED_DIR / "sft_train.jsonl", sft_with_sys)
    write_jsonl(CURATED_DIR / "sft_train_no_system.jsonl", sft_no_sys)
    write_jsonl(CURATED_DIR / "refusals_for_abliteration.jsonl", refusals)

    # Temizlik raporu oluştur
    tot_conv = sum(s["conversations"] for s in per_video_stats)
    tot_msgs = sum(s["messages"] for s in per_video_stats)
    tot_turns = sum(s["turns"] for s in per_video_stats)
    tot_words = sum(s["words"] for s in per_video_stats)
    tot_can_words = sum(s["can_words"] for s in per_video_stats)

    lines = [
        "# Faz 1: Veri Kürasyonu & Temizlik Raporu",
        "",
        "5 videonun tamamı bağlamsal olarak elden geçirildi; ham `output/` arşivine dokunulmadan eğitime hazır altın veri seti üretildi.",
        "",
        "## Video Bazlı Özet",
        "",
        "| Video | SFT Sohbeti | Tur (Çift) | Toplam Mesaj | Toplam Kelime | CanGPT Kelime | Ayrılan Reddetme | Belirsiz Soru |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in per_video_stats:
        lines.append(
            f"| `{s['video_id']}` | {s['conversations']} | {s['turns']} | {s['messages']} | "
            f"{s['words']:,} | {s['can_words']:,} | {s['refusals']} | {s['uncertain']} |"
        )
    lines.append(
        f"| **TOPLAM** | **{tot_conv}** | **{tot_turns}** | **{tot_msgs}** | "
        f"**{tot_words:,}** | **{tot_can_words:,}** | **{len(refusals)}** | **{len(all_uncertain)}** |"
    )
    lines.extend(
        [
            "",
            "## Üretilen Dosyalar",
            "- `data_curated/sft_train.jsonl`: Sistem promptu ekli, SFT eğitimine hazır çok turlu sohbet seti.",
            "- `data_curated/sft_train_no_system.jsonl`: Sistem promptsuz saf `user`/`assistant` SFT seti.",
            "- `data_curated/refusals_for_abliteration.jsonl`: Faz 3 (Abliteration) ve Faz 4 (DPO negatif) için 29 gerçek kurumsal reddetme çifti.",
            "- `data_curated/cangpt_lore.json`: Yapılandırılmış CanGPT karakter, olay ve iç şaka hafızası.",
            "- `data_curated/system_prompt.md`: CanGPT sistem karakter talimatı.",
            "",
            f"## Kullanıcı Onayı Bekleyen Belirsiz Noktalar ({len(all_uncertain)} kayıt)",
            "",
        ]
    )
    for idx, u in enumerate(all_uncertain, start=1):
        ts_part = ""
        if u.get("yt_url") and u.get("yt_ts"):
            ts_part = f" · [▶️ {u['yt_ts']}]({u['yt_url']})"
        lines.append(f"{idx}. **`{u['video_id']}`**{ts_part} — `{u.get('quote', '')}`")
        lines.append(f"   - **Soru:** {u.get('question', '')}")
        lines.append(f"   - **Şu anki işlem:** {u.get('current_action', '')}")

    report_path = CURATED_DIR / "cleaning_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"[TAMAMLANDI] Faz 1 doğrulaması %100 geçti!\n"
        f"  SFT Sohbetleri : {tot_conv} sohbet | {tot_turns} tur ({tot_msgs} mesaj) | {tot_words:,} kelime ({tot_can_words:,} CanGPT)\n"
        f"  Reddetme Seti  : {len(refusals)} çift (Abliteration / DPO için ayrıldı)\n"
        f"  Belirsiz Soru  : {len(all_uncertain)} kayıt -> {report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
