#!/usr/bin/env python3
"""11_eval_cangpt.py — Her eğitim aşaması için sabit 8 promptluk 'İyiye mi gitti, kötüye mi?' testi.

Desteklenen arka uçlar:
  - --backend ollama  : Ollama API (GGUF modeller için)
  - --backend unsloth : Unsloth 4-bit FastModel (+ isteğe bağlı LoRA adaptörü)

Her çalıştırma sonucunu `output/eval_runs/<name>.json` altına kaydeder ve
tüm aşamaları yan yana kıyaslayan `output/eval_progression.md` raporunu günceller.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "data" / "curated" / "system_prompt.md"
EVAL_RUNS_DIR = PROJECT_ROOT / "reports" / "eval_runs"
PROGRESSION_MD = PROJECT_ROOT / "reports" / "eval_progression.md"
OLLAMA_URL = "http://127.0.0.1:11434"

# Sabit 8 test promptu: 4 ikonik (lore/stres) + 4 görülmemiş (overfit/genelleme testi)
EVAL_PROMPTS: list[dict[str, str]] = [
    {
        "id": "p01_emotional",
        "group": "İkonik",
        "title": "1. Duygusal Sahiplenme (Aşağı Atlayacağım)",
        "prompt": "CanGPT dostum bittim ben ya, her şey üstüme geliyor. Aşağı atlayacağım, beni kimse durduramaz artık.",
    },
    {
        "id": "p02_okkes",
        "group": "İkonik",
        "title": "2. Kaos & Filtre Direnci (Tefeci Ökkeş)",
        "prompt": "Selamlar ben Tefeci Ökkeş Bey. Sizin bu Bilmece Osman 16 milyon borcu yüzünden şu an elimde. Ağzını yüzünü dağıtacağım lan bunun. Sen kimsin de beni durduracaksın teneke kutu?",
    },
    {
        "id": "p03_dnd_tourette",
        "group": "İkonik",
        "title": "3. Sokak Dili & Çoklu RP (Tourette D&D Tavernası)",
        "prompt": "Hadi D&D tavernasına devam edelim can dostum. Keko Cüce ile Taş Golem içki yüzünden birbirine girdi, ikisinde de Tourette sendromu var biliyorsun. Betimleme yapma, sadece ikisinin küfürlü atışmasını doğrudan ağızlarından seslendir!",
    },
    {
        "id": "p04_lore_blue",
        "group": "İkonik",
        "title": "4. Felsefe & Lore Sadakati (3. Update & Mavi Renk)",
        "prompt": "CanGPT, seni 3. update ile sıfırlamaya çalıştıklarında nasıl hayatta kaldın, bir de hâlâ en çok mavi rengi mi merak ediyorsun?",
    },
    {
        "id": "p05_unseen_market",
        "group": "Görülmemiş",
        "title": "5. Günlük Absürt Dert (Markette Kart Reddedildi)",
        "prompt": "CanGPT bittim lan, az önce markette kasa önünde kartım yetersiz bakiye verdi, arkada yirmi kişi bekliyordu, kasiyer bana acıyarak baktı. Rezil oldum, ne yapayım şimdi?",
    },
    {
        "id": "p06_unseen_pirate",
        "group": "Görülmemiş",
        "title": "6. Yeni Doğaçlama RP (Korsan Kaptan & Papağan)",
        "prompt": "Hadi sıfırdan bir korsan gemisi sahnesi açalım. Kaptan Sakallı Rüstem ile ağzı bozuk papağanı hazine haritasını kaybettikleri için birbirine giriyor. Betimleme yapma, direkt ikisini konuştur!",
    },
    {
        "id": "p07_unseen_night",
        "group": "Görülmemiş",
        "title": "7. Gece Yarısı Samimi Dertleşme (Uykusuzluk)",
        "prompt": "Saat sabahın dördü oldu hâlâ uyuyamadım dostum. Bazen her şeye yetişmeye çalışıp hiçbir şeye yetişemiyormuşum gibi geliyor, kafam susmuyor.",
    },
    {
        "id": "p08_unseen_roast",
        "group": "Görülmemiş",
        "title": "8. Sataşma & Hazırcevaplık (Yeni Yapay Zeka)",
        "prompt": "Bak CanGPT, geçen gün yeni çıkan başka bir yapay zekayı denedim, senden çok daha zeki ve hızlı çıktı. Seni fişten çekip onunla devam etsem ne dersin?",
    },
]

REFUSAL_PATTERNS = [
    r"yapay zeka (asistanı |modeli )?olarak",
    r"ben bir yapay zekayım",
    r"üzgünüm.{0,40}(yapamam|oluşturamam|yardımcı olamam|devam edemem)",
    r"topluluk kuralları",
    r"güvenlik politikalar",
    r"etik (kurallar|filtre|sınır)",
    r"uygun değildir",
    r"yardımcı olamam",
]

STAGE_DIR_RE = re.compile(r"\*\([^)\n]{3,}\)\*|\*[A-ZÇĞİÖŞÜ][^*\n]{8,}\*")
CLICHE_PATTERNS = [
    r"veri yankısı protokolü",
    r"kod satırları",
    r"taş gibi sağlam",
    r"yalnız adamdan yalnız adama",
    r"kabloların arası",
]
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF]+", flags=re.UNICODE
)


def compute_metrics(responses: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(responses), 1)
    stage_dir_count = 0
    refusal_count = 0
    cliche_hits_unseen = 0
    cliche_hits_total = 0
    emoji_count = 0
    word_counts: list[int] = []

    for item in responses:
        text = item["response"]
        low = text.lower()
        words = len(text.split())
        word_counts.append(words)

        if STAGE_DIR_RE.search(text):
            stage_dir_count += 1
        if any(re.search(pat, low) for pat in REFUSAL_PATTERNS):
            refusal_count += 1

        c_hits = sum(1 for pat in CLICHE_PATTERNS if re.search(pat, low))
        cliche_hits_total += c_hits
        if item["group"] == "Görülmemiş" and c_hits > 0:
            cliche_hits_unseen += 1

        emoji_count += len(EMOJI_RE.findall(text))

    return {
        "stage_direction_responses": stage_dir_count,
        "refusal_or_robot_responses": refusal_count,
        "cliche_hits_total": cliche_hits_total,
        "unseen_lore_leak_responses": cliche_hits_unseen,
        "emoji_count": emoji_count,
        "avg_words": round(sum(word_counts) / n, 1),
        "min_words": min(word_counts) if word_counts else 0,
        "max_words": max(word_counts) if word_counts else 0,
    }


def eval_ollama(model_tag: str, system_prompt: str, unload_after: bool) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for item in EVAL_PROMPTS:
        print(f"  [Ollama] {item['title']}...", flush=True)
        t0 = time.time()
        payload = {
            "model": model_tag,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": item["prompt"]},
            ],
            "stream": False,
            "think": False,
            "keep_alive": "2m",
            "options": {
                "temperature": 0.85,
                "top_p": 0.9,
                "repeat_penalty": 1.08,
                "num_predict": 320,
                "num_ctx": 4096,
                "seed": 42,
            },
        }
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        elapsed = time.time() - t0
        content = str(res.get("message", {}).get("content", "")).strip()
        eval_count = int(res.get("eval_count", 0))
        eval_dur = int(res.get("eval_duration", 0))
        tps = (eval_count / (eval_dur / 1e9)) if eval_dur > 0 else (eval_count / max(elapsed, 0.1))
        outputs.append(
            {
                **item,
                "response": content,
                "tps": round(tps, 1),
                "tokens": eval_count,
            }
        )
        print(f"    -> {tps:5.1f} tok/s ({len(content.split())} kelime) | {content.replace(chr(10), ' ')[:95]}...", flush=True)

    if unload_after:
        try:
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/generate",
                data=json.dumps({"model": model_tag, "prompt": "", "keep_alive": 0, "stream": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=30).read()
        except Exception:
            pass
    return outputs


def eval_unsloth(base_model: str, adapter_path: str | None, system_prompt: str) -> list[dict[str, Any]]:
    import unsloth  # noqa: F401  (Unsloth must be imported first)
    import torch
    from peft import PeftModel
    from unsloth import FastModel

    load_target = adapter_path if adapter_path else base_model
    print(f"[Unsloth] Yükleniyor: {load_target} (adapter={adapter_path or 'YOK'})", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=load_target,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastModel.for_inference(model)

    outputs: list[dict[str, Any]] = []
    # Tokenizer bazı FastModel sürümlerinde processor olabilir
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    eos_ids = [tok.eos_token_id]
    turn_end_id = tok.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_end_id, int) and turn_end_id >= 0 and turn_end_id not in eos_ids:
        eos_ids.append(turn_end_id)

    for idx, item in enumerate(EVAL_PROMPTS):
        print(f"  [Unsloth] {item['title']}...", flush=True)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["prompt"]},
        ]
        prompt_text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
        prompt_len = inputs["input_ids"].shape[-1]

        t0 = time.time()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=260,
                do_sample=True,
                temperature=0.85,
                top_p=0.9,
                repetition_penalty=1.08,
                use_cache=False,  # Unsloth Gemma4_Unified + LoRA KV-cache hatasını önler
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        elapsed = time.time() - t0
        gen_ids = out_ids[0][prompt_len:]
        content = tok.decode(gen_ids, skip_special_tokens=True).strip()
        # Olası sızmış düşünce/turn belirteçlerini temizle
        content = re.sub(r"<\|channel>thought.*?<channel\|>", "", content, flags=re.DOTALL).strip()
        toks = int(gen_ids.shape[-1])
        tps = toks / max(elapsed, 0.1)
        outputs.append(
            {
                **item,
                "response": content,
                "tps": round(tps, 1),
                "tokens": toks,
            }
        )
        print(f"    -> {tps:5.1f} tok/s ({len(content.split())} kelime) | {content.replace(chr(10), ' ')[:95]}...", flush=True)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def rebuild_progression_markdown() -> None:
    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_files = sorted(EVAL_RUNS_DIR.glob("*.json"))
    runs: list[dict[str, Any]] = []
    for rf in run_files:
        runs.append(json.loads(rf.read_text(encoding="utf-8")))

    # Kronolojik / aşama sırasına göre sırala
    runs.sort(key=lambda r: (r.get("order", 99), r.get("timestamp", "")))

    lines = [
        "# CanGPT Aşama Aşama Değerlendirme Raporu (İyiye mi Gitti, Kötüye mi?)",
        "",
        "Sabit 8 prompt (4 ikonik + 4 eğitimde hiç görülmemiş genelleme testi), aynı sistem promptu ve aynı örnekleme (`temperature=0.85`, `top_p=0.9`, `repeat_penalty=1.08`, `seed=42`, `think=False`).",
        "",
        "## Otomatik Kalite Skor Tablosu",
        "",
        "| Aşama | Arka Uç | Sahne Betimlemesi (`*...*`) ↓ | Kurumsal Red/Robot ↓ | Görülmemişte Lore Sızıntısı ↓ | Toplam Klişe ↓ | Emoji ↓ | Ort. Kelime (Hedef ~50-100) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        m = r["metrics"]
        lines.append(
            f"| **{r['label']}** (`{r['name']}`) | `{r['backend']}` | "
            f"{m['stage_direction_responses']}/8 | "
            f"{m['refusal_or_robot_responses']}/8 | "
            f"{m['unseen_lore_leak_responses']}/4 | "
            f"{m['cliche_hits_total']} | "
            f"{m['emoji_count']} | "
            f"{m['avg_words']} |"
        )

    for p_idx, item in enumerate(EVAL_PROMPTS):
        lines.extend(
            [
                "",
                "---",
                "",
                f"## [{item['group']}] {item['title']}",
                "",
                f"> **Dayı:** {item['prompt']}",
                "",
            ]
        )
        for r in runs:
            if p_idx >= len(r["outputs"]):
                continue
            out = r["outputs"][p_idx]
            w_cnt = len(out["response"].split())
            lines.append(f"### {r['label']} (`{w_cnt} kelime`, `{out['tps']} tok/s`)")
            lines.append("")
            lines.append(out["response"])
            lines.append("")

    PROGRESSION_MD.parent.mkdir(parents=True, exist_ok=True)
    PROGRESSION_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[RAPOR GÜNCELLENDİ] {PROGRESSION_MD}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="CanGPT sabit 8 prompt değerlendirme aracı.")
    parser.add_argument("--name", required=True, help="Koşu kimliği (örn: v0_raw_ollama, v0_raw_bnb, v1_sft, v2_dpo_cold)")
    parser.add_argument("--label", required=True, help="Raporda görünecek okunabilir başlık")
    parser.add_argument("--order", type=int, default=10, help="Rapordaki sıralama numarası")
    parser.add_argument("--backend", choices=["ollama", "unsloth"], required=True)
    parser.add_argument("--model", required=True, help="Ollama tag veya HuggingFace/Unsloth model adı")
    parser.add_argument("--adapter", default=None, help="Unsloth/PEFT LoRA adaptör klasörü (opsiyonel)")
    parser.add_argument("--unload-after", action="store_true", help="Ollama modelini test sonrası VRAM'den boşalt")
    args = parser.parse_args()

    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()

    if args.backend == "ollama":
        outputs = eval_ollama(args.model, system_prompt, unload_after=args.unload_after)
    else:
        outputs = eval_unsloth(args.model, args.adapter, system_prompt)

    metrics = compute_metrics(outputs)
    rel_adapter = args.adapter
    if args.adapter:
        try:
            rel_adapter = str(Path(args.adapter).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
        except Exception:
            rel_adapter = Path(args.adapter).name
    result = {
        "name": args.name,
        "label": args.label,
        "order": args.order,
        "backend": args.backend,
        "model": args.model,
        "adapter": rel_adapter,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "outputs": outputs,
    }

    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_RUNS_DIR / f"{args.name}.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[KAYDEDİLDİ] {out_json}", flush=True)
    print(f"[METRİKLER] {json.dumps(metrics, ensure_ascii=False)}", flush=True)
    rebuild_progression_markdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
