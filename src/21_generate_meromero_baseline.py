#!/usr/bin/env python3
"""21_generate_meromero_baseline.py — G4-MeroMero-26B-A4B'nin 96 zirve turu (conv 6-15) için kendi Ham cevaplarını üretir.

Amaç: Sabit Zirve Pusulası fark vektörünü Gemma 12B'nin değil, doğrudan G4-MeroMero'nun kendi
Ham cevabına (h(CanGPT) - h(MeroMero_Ham)) göre çıkarmak.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DPO = PROJECT_ROOT / "data" / "training" / "dpo_context.jsonl"
OUT_DPO = PROJECT_ROOT / "data" / "training" / "dpo_context_meromero_peak.jsonl"
OUT_COLD = PROJECT_ROOT / "data" / "training" / "dpo_cold_meromero_peak.jsonl"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_TAG = "hf.co/mradermacher/G4-MeroMero-26B-A4B-i1-GGUF:IQ4_XS"


def parse_gemma4_prompt_to_messages(prompt_str: str) -> list[dict[str, str]]:
    """<|turn>role\ncontent<turn|> bloklarını Ollama chat messages listesine çevirir."""
    msgs: list[dict[str, str]] = []
    for m in re.finditer(r"<\|turn>(system|user|model)\n(.*?)<turn\|>", prompt_str, flags=re.DOTALL):
        role = m.group(1)
        content = m.group(2).strip()
        if role == "model":
            role = "assistant"
        if content:
            msgs.append({"role": role, "content": content})
    return msgs


def call_ollama_chat(messages: list[dict[str, str]], max_tokens: int = 240) -> tuple[str, float]:
    payload = {
        "model": MODEL_TAG,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.08,
            "num_predict": max_tokens,
            "num_ctx": 4096,
        },
        "keep_alive": "10m",
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    text = (data.get("message", {}).get("content") or "").strip()
    eval_cnt = data.get("eval_count") or len(text.split())
    eval_dur = (data.get("eval_duration") or int(elapsed * 1e9)) / 1e9
    tps = eval_cnt / max(eval_dur, 0.05)
    return text, tps


def unload_ollama() -> None:
    try:
        payload = {"model": MODEL_TAG, "keep_alive": 0}
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30):
            pass
        print("[OLLAMA] MeroMero VRAM'den boşaltıldı (keep_alive=0).", flush=True)
    except Exception as exc:
        print(f"[UYARI] Ollama boşaltma uyarısı: {exc}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="G4-MeroMero baseline üretici (context veya cold/soğuk)")
    parser.add_argument("--cold", action="store_true", help="Sıfır sistem promptu + sıfır sohbet geçmişi (tamamen soğuk standart MeroMero)")
    args = parser.parse_args()

    out_path = OUT_COLD if args.cold else OUT_DPO
    mode_tag = "SOĞUK (Sıfır Prompt)" if args.cold else "BAĞLAMLI"

    rows = [json.loads(l) for l in SRC_DPO.read_text(encoding="utf-8").splitlines() if l.strip()]
    peak_rows = [r for r in rows if int(r["meta"]["key"].split("_")[0][1:]) >= 6]
    print(f"[MEROMERO {mode_tag}] Hedef: {len(peak_rows)} zirve turu (conv 6-15) | Model: {MODEL_TAG}", flush=True)

    # Kaldığı yerden devam desteği
    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for l in out_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                done[obj["meta"]["key"]] = obj
        print(f"  [DEVAM] Daha önce tamamlanan: {len(done)}/{len(peak_rows)}", flush=True)

    t_start = time.time()
    out_rows: list[dict[str, Any]] = []
    tps_list: list[float] = []

    try:
        for idx, r in enumerate(peak_rows, start=1):
            key = r["meta"]["key"]
            if key in done:
                out_rows.append(done[key])
                continue
            msgs = parse_gemma4_prompt_to_messages(r["prompt"])
            if args.cold:
                # Sadece son kullanıcı mesajı — sıfır sistem promptu, sıfır geçmiş!
                last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
                msgs = [{"role": "user", "content": last_user}]
            mero_ans, tps = call_ollama_chat(msgs, max_tokens=240)
            tps_list.append(tps)

            new_r = {
                "prompt": r["prompt"],
                "chosen": r["chosen"],
                "rejected": mero_ans + "<turn|>\n",
                "meta": {
                    **r["meta"],
                    "mode": "cold" if args.cold else "context",
                    "rejected_source": MODEL_TAG,
                },
            }
            out_rows.append(new_r)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(new_r, ensure_ascii=False) + "\n")

            if idx % 10 == 0 or idx == len(peak_rows):
                avg_tps = sum(tps_list) / max(len(tps_list), 1)
                print(
                    f"  [MEROMERO {mode_tag}] {idx}/{len(peak_rows)} ({time.time() - t_start:.1f}s | ort {avg_tps:.1f} tok/s) | {key}: {mero_ans.replace(chr(10), ' ')[:65]}...",
                    flush=True,
                )
    finally:
        unload_ollama()

    print(f"\n[TAMAMLANDI] {len(out_rows)} zirve çifti kaydedildi -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
