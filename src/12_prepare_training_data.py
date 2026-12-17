#!/usr/bin/env python3
"""12_prepare_training_data.py — SFT pencereli verisi + A/B DPO veri setlerini üretir.

Üretilen dosyalar:
  1. data_curated/sft_windowed.jsonl
       - 16 sohbeti `google/gemma-4-12B-it` tokenizer ile `<= 1960` token pencerelerine böler
         (sıfır kesilme/truncation, 1 tur örtüşmeli bağlam koruması).
  2. data_curated/dpo_cold.jsonl   (Deney A — Kullanıcının hipotezi)
       - `prompt`: Sistem promptlu + son 3 turluk sohbet geçmişi + kullanıcı mesajı
       - `chosen`: Gerçek CanGPT cevabı
       - `rejected`: Ham Gemma 4 12B'nin HİÇBİR sistem promptu ve sohbet geçmişi OLMADAN verdiği standart cevap
  3. data_curated/dpo_context.jsonl (Deney B — Bağlam içi / On-policy hard negatives)
       - `prompt`: Aynı sistem promptlu + son 3 turluk sohbet geçmişi + kullanıcı mesajı
       - `chosen`: Gerçek CanGPT cevabı
       - `rejected`: Ham Gemma 4 12B'nin sistem promptu + sohbet geçmişi VERİLEREK ürettiği ham cevap
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SFT_IN_PATH = PROJECT_ROOT / "data" / "curated" / "sft_train.jsonl"
SFT_OUT_PATH = PROJECT_ROOT / "data" / "training" / "sft_windowed.jsonl"
DPO_COLD_PATH = PROJECT_ROOT / "data" / "training" / "dpo_cold.jsonl"
DPO_CTX_PATH = PROJECT_ROOT / "data" / "training" / "dpo_context.jsonl"
DPO_CACHE_PATH = PROJECT_ROOT / "data" / "training" / "dpo_ollama_cache.jsonl"

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M"
DEFAULT_HF_TOKENIZER = "google/gemma-4-12B-it"


def load_tokenizer(model_id: str) -> Any:
    try:
        return AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_id)


def render_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def count_tokens(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> int:
    text = render_chat(tokenizer, messages, add_generation_prompt=add_generation_prompt)
    return len(tokenizer.encode(text, add_special_tokens=False))


def build_windowed_sft(
    conversations: list[dict[str, Any]],
    tokenizer: Any,
    max_tokens: int = 1960,
    overlap_turns: int = 1,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    total_pairs_in = 0
    covered_pairs: set[tuple[int, int]] = set()

    for conv_idx, conv in enumerate(conversations):
        msgs = conv["messages"]
        sys_msg = msgs[0] if msgs and msgs[0]["role"] == "system" else None
        body = msgs[1:] if sys_msg else msgs

        pairs: list[tuple[int, dict[str, str], dict[str, str]]] = []
        i = 0
        while i + 1 < len(body):
            if body[i]["role"] == "user" and body[i + 1]["role"] == "assistant":
                pairs.append((len(pairs), body[i], body[i + 1]))
                i += 2
            else:
                i += 1
        total_pairs_in += len(pairs)

        full_msgs = ([sys_msg] if sys_msg else []) + [m for _, u, a in pairs for m in (u, a)]
        full_toks = count_tokens(tokenizer, full_msgs)
        if full_toks <= max_tokens:
            for p_idx, _, _ in pairs:
                covered_pairs.add((conv_idx, p_idx))
            windows.append(
                {
                    "messages": full_msgs,
                    "meta": {
                        "conv_idx": conv_idx,
                        "window_idx": 0,
                        "turn_range": [0, len(pairs) - 1],
                        "tokens": full_toks,
                    },
                }
            )
            continue

        # Kayar pencere ile böl
        start = 0
        w_idx = 0
        while start < len(pairs):
            cur_msgs = [sys_msg] if sys_msg else []
            end = start
            while end < len(pairs):
                cand = cur_msgs + [pairs[end][1], pairs[end][2]]
                if count_tokens(tokenizer, cand) <= max_tokens:
                    cur_msgs = cand
                    end += 1
                else:
                    if end == start:
                        # Tek bir tur bile max_tokens aşıyorsa yine de al (kesilmemesi için uyar)
                        cur_msgs = cand
                        end += 1
                    break

            for p_i in range(start, end):
                covered_pairs.add((conv_idx, p_i))
            tok_cnt = count_tokens(tokenizer, cur_msgs)
            windows.append(
                {
                    "messages": cur_msgs,
                    "meta": {
                        "conv_idx": conv_idx,
                        "window_idx": w_idx,
                        "turn_range": [start, end - 1],
                        "tokens": tok_cnt,
                    },
                }
            )
            w_idx += 1
            if end >= len(pairs):
                break
            next_start = max(start + 1, end - overlap_turns)
            start = next_start

    tok_list = [w["meta"]["tokens"] for w in windows]
    print(
        f"[SFT PENCERELEME] {len(conversations)} sohbet ({total_pairs_in} tur) -> "
        f"{len(windows)} pencere | kapsanan tur: {len(covered_pairs)}/{total_pairs_in} | "
        f"token min/medyan/max: {min(tok_list)} / {int(statistics.median(tok_list))} / {max(tok_list)}",
        flush=True,
    )
    assert len(covered_pairs) == total_pairs_in, "Bazı turlar pencerelere dahil edilemedi!"
    return windows


def query_ollama(model_tag: str, messages: list[dict[str, str]], seed: int = 42) -> str:
    payload = {
        "model": model_tag,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.08,
            "num_predict": 260,
            "num_ctx": 4096,
            "seed": seed,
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
    return str(res.get("message", {}).get("content", "")).strip()


def unload_ollama(model_tag: str) -> None:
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


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        cache[obj["key"]] = obj
    return cache


def build_dpo_datasets(
    conversations: list[dict[str, Any]],
    tokenizer: Any,
    ollama_model: str,
    max_prompt_tokens: int = 1200,
    max_total_tokens: int = 1980,
    min_user_words: int = 4,
    min_chosen_words: int = 12,
    history_turns: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache = load_cache(DPO_CACHE_PATH)
    candidates: list[dict[str, Any]] = []

    for conv_idx, conv in enumerate(conversations):
        msgs = conv["messages"]
        sys_msg = msgs[0] if msgs and msgs[0]["role"] == "system" else None
        body = msgs[1:] if sys_msg else msgs

        pairs: list[tuple[dict[str, str], dict[str, str]]] = []
        i = 0
        while i + 1 < len(body):
            if body[i]["role"] == "user" and body[i + 1]["role"] == "assistant":
                pairs.append((body[i], body[i + 1]))
                i += 2
            else:
                i += 1

        for turn_idx, (u_msg, a_msg) in enumerate(pairs):
            if len(u_msg["content"].split()) < min_user_words:
                continue
            if len(a_msg["content"].split()) < min_chosen_words:
                continue

            # Eğitim promptunu oluştur (sistem prompt + en fazla 3 önceki tur + mevcut user)
            hist_start = max(0, turn_idx - history_turns)
            hist_pairs = pairs[hist_start:turn_idx]

            # Prompt max_prompt_tokens içine sığana kadar en eski geçmiş turunu kırp
            while True:
                p_msgs: list[dict[str, str]] = []
                if sys_msg:
                    p_msgs.append(sys_msg)
                for hu, ha in hist_pairs:
                    p_msgs.append(hu)
                    p_msgs.append(ha)
                p_msgs.append(u_msg)
                if count_tokens(tokenizer, p_msgs, add_generation_prompt=True) <= max_prompt_tokens or not hist_pairs:
                    break
                hist_pairs = hist_pairs[1:]

            candidates.append(
                {
                    "key": f"c{conv_idx:02d}_t{turn_idx:03d}",
                    "conv_idx": conv_idx,
                    "turn_idx": turn_idx,
                    "prompt_messages": p_msgs,
                    "user_only_messages": [{"role": "user", "content": u_msg["content"]}],
                    "chosen_text": a_msg["content"].strip(),
                }
            )

    print(f"[DPO ADAYLARI] Toplam {len(candidates)} nitelikli tur seçildi (önbellekte: {len(cache)}).", flush=True)

    t_start = time.time()
    DPO_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DPO_CACHE_PATH.open("a", encoding="utf-8") as cf:
        for idx, cand in enumerate(candidates, start=1):
            key = cand["key"]
            if key in cache and cache[key].get("rejected_cold") and cache[key].get("rejected_context"):
                continue

            seed = 1000 + idx
            rej_cold = query_ollama(ollama_model, cand["user_only_messages"], seed=seed)
            rej_ctx = query_ollama(ollama_model, cand["prompt_messages"], seed=seed)

            rec = {
                "key": key,
                "rejected_cold": rej_cold,
                "rejected_context": rej_ctx,
            }
            cache[key] = rec
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()

            if idx % 10 == 0 or idx == len(candidates):
                elapsed = time.time() - t_start
                print(
                    f"  [DPO ÜRETİM] {idx}/{len(candidates)} tamamlandı ({elapsed:.1f}s) | son: {key}",
                    flush=True,
                )

    # Gemma 4 chat şablonuyla önceden formatlı (enable_thinking=False garantili!) DPO kayıtları oluştur
    dpo_cold: list[dict[str, Any]] = []
    dpo_context: list[dict[str, Any]] = []

    for cand in candidates:
        rec = cache[cand["key"]]
        prompt_str = render_chat(tokenizer, cand["prompt_messages"], add_generation_prompt=True)
        chosen_str = cand["chosen_text"].strip() + "<turn|>\n"
        rej_cold_str = rec["rejected_cold"].strip() + "<turn|>\n"
        rej_ctx_str = rec["rejected_context"].strip() + "<turn|>\n"

        # Boş veya chosen ile neredeyse aynı rejected varsa ele
        p_toks = len(tokenizer.encode(prompt_str, add_special_tokens=False))
        c_toks = len(tokenizer.encode(chosen_str, add_special_tokens=False))
        rc_toks = len(tokenizer.encode(rej_cold_str, add_special_tokens=False))
        rx_toks = len(tokenizer.encode(rej_ctx_str, add_special_tokens=False))

        if rec["rejected_cold"].strip() and rec["rejected_cold"].strip() != cand["chosen_text"].strip():
            if p_toks + max(c_toks, rc_toks) <= max_total_tokens:
                dpo_cold.append(
                    {
                        "prompt": prompt_str,
                        "chosen": chosen_str,
                        "rejected": rej_cold_str,
                        "meta": {
                            "key": cand["key"],
                            "mode": "cold",
                            "prompt_tokens": p_toks,
                            "chosen_tokens": c_toks,
                            "rejected_tokens": rc_toks,
                        },
                    }
                )

        if rec["rejected_context"].strip() and rec["rejected_context"].strip() != cand["chosen_text"].strip():
            if p_toks + max(c_toks, rx_toks) <= max_total_tokens:
                dpo_context.append(
                    {
                        "prompt": prompt_str,
                        "chosen": chosen_str,
                        "rejected": rej_ctx_str,
                        "meta": {
                            "key": cand["key"],
                            "mode": "context",
                            "prompt_tokens": p_toks,
                            "chosen_tokens": c_toks,
                            "rejected_tokens": rx_toks,
                        },
                    }
                )

    print(
        f"[DPO HAZIR] dpo_cold: {len(dpo_cold)} çift | dpo_context: {len(dpo_context)} çift",
        flush=True,
    )
    return dpo_cold, dpo_context


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="SFT pencereli verisi + A/B DPO veri setlerini hazırlar.")
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--tokenizer", default=DEFAULT_HF_TOKENIZER)
    parser.add_argument("--unload-after", action="store_true", help="İşlem bitince Ollama modelini VRAM'den boşalt")
    args = parser.parse_args()

    conversations = [
        json.loads(line)
        for line in SFT_IN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tokenizer = load_tokenizer(args.tokenizer)

    # Gemma 4 generation prompt yapısını doğrula
    sample_prompt = render_chat(
        tokenizer,
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "HI"}],
        add_generation_prompt=True,
    )
    print(f"[ŞABLON DOĞRULAMA] add_generation_prompt=True -> {sample_prompt!r}", flush=True)

    windows = build_windowed_sft(conversations, tokenizer)
    write_jsonl(SFT_OUT_PATH, windows)
    print(f"[YAZILDI] {SFT_OUT_PATH}", flush=True)

    dpo_cold, dpo_context = build_dpo_datasets(conversations, tokenizer, args.ollama_model)
    write_jsonl(DPO_COLD_PATH, dpo_cold)
    write_jsonl(DPO_CTX_PATH, dpo_context)
    print(f"[YAZILDI] {DPO_COLD_PATH}", flush=True)
    print(f"[YAZILDI] {DPO_CTX_PATH}", flush=True)

    if args.unload_after:
        unload_ollama(args.ollama_model)
        print("[VRAM] Ollama modeli boşaltıldı (keep_alive=0).", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
