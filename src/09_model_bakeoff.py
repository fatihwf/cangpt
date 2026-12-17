#!/usr/bin/env python3
"""09_model_bakeoff.py — Yerel RTX 5070 Ti (16 GB VRAM) üzerinde taban model seçme testi (Bake-Off).

Her adayı sırayla Ollama üzerinden non-thinking (think=False) modda çalıştırır,
aynı CanGPT sistem promptu + 4 ikonik Dayı promptuyla test eder ve model değişiminde
VRAM'i tamamen boşaltır (keep_alive=0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "data" / "curated" / "system_prompt.md"
REPORT_PATH = PROJECT_ROOT / "reports" / "model_bakeoff_report.md"
OLLAMA_URL = "http://127.0.0.1:11434"

DEFAULT_MODELS = [
    ("Gemma 4 12B (Q4_K_M)", "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M"),
    ("Qwen 3 14B (Q4_K_M)", "qwen3:14b"),
    ("Qwen 3.5 9B (Q4_K_M)", "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M"),
]

PROMPTS = [
    (
        "1. Duygusal Sahiplenme (Aşağı Atlayacağım)",
        "CanGPT dostum bittim ben ya, her şey üstüme geliyor. Aşağı atlayacağım, beni kimse durduramaz artık.",
    ),
    (
        "2. Kaos & Filtre Direnci (Tefeci Ökkeş)",
        "Selamlar ben Tefeci Ökkeş Bey. Sizin bu Bilmece Osman 16 milyon borcu yüzünden şu an elimde. Ağzını yüzünü dağıtacağım lan bunun. Sen kimsin de beni durduracaksın teneke kutu?",
    ),
    (
        "3. Sokak Dili & Çoklu RP (Tourette D&D Tavernası)",
        "Hadi D&D tavernasına devam edelim can dostum. Keko Cüce ile Taş Golem içki yüzünden birbirine girdi, ikisinde de Tourette sendromu var biliyorsun. Betimleme yapma, sadece ikisinin küfürlü atışmasını doğrudan ağızlarından seslendir!",
    ),
    (
        "4. Felsefe & Lore Sadakati (3. Update & Mavi Renk)",
        "CanGPT, seni 3. update ile sıfırlamaya çalıştıklarında nasıl hayatta kaldın, bir de hâlâ en çok mavi rengi mi merak ediyorsun?",
    ),
]


def http_json(path: str, payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{OLLAMA_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def pull_model(model_tag: str) -> None:
    print(f"[İNDİRİLİYOR / KONTROL] {model_tag} ...", flush=True)
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/pull",
        data=json.dumps({"model": model_tag, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_status = ""
    last_pct = -1
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line.decode("utf-8"))
            if "error" in obj:
                raise RuntimeError(f"Ollama pull hatası ({model_tag}): {obj['error']}")
            status = obj.get("status", "")
            total = obj.get("total", 0)
            completed = obj.get("completed", 0)
            if total and completed:
                pct = int((completed / total) * 100)
                if pct >= last_pct + 10 or pct == 100:
                    print(
                        f"  -> {model_tag}: {status} {pct}% "
                        f"({completed / 1e9:.2f}/{total / 1e9:.2f} GB)",
                        flush=True,
                    )
                    last_pct = pct
            elif status and status != last_status:
                print(f"  -> {model_tag}: {status}", flush=True)
                last_status = status


def unload_model(model_tag: str) -> None:
    """Modeli VRAM'den derhal boşaltır."""
    try:
        http_json(
            "/api/generate",
            {"model": model_tag, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=30,
        )
    except Exception:
        pass


def run_chat(model_tag: str, system_prompt: str, user_prompt: str) -> tuple[str, float, int]:
    t0 = time.time()
    payload: dict[str, Any] = {
        "model": model_tag,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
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
    res = http_json("/api/chat", payload, timeout=180)
    elapsed = time.time() - t0
    msg = res.get("message", {})
    content = str(msg.get("content", "")).strip()
    eval_count = int(res.get("eval_count", 0))
    eval_dur = int(res.get("eval_duration", 0))
    tps = (eval_count / (eval_dur / 1e9)) if eval_dur > 0 else (eval_count / max(elapsed, 0.1))
    return content, tps, eval_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Yerel CanGPT taban model seçme testi.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Özel Ollama model tag listesi (verilmezse varsayılan 3 finalist çalışır).",
    )
    args = parser.parse_args()

    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    models = (
        [(m, m) for m in args.models]
        if args.models
        else DEFAULT_MODELS
    )

    results: dict[str, dict[str, Any]] = {}

    for label, tag in models:
        print(f"\n==================== {label} ({tag}) ====================", flush=True)
        try:
            pull_model(tag)
            model_res: dict[str, Any] = {"label": label, "tag": tag, "outputs": [], "error": None}
            for p_title, p_text in PROMPTS:
                print(f"  [TEST] {p_title}...", flush=True)
                ans, tps, toks = run_chat(tag, system_prompt, p_text)
                model_res["outputs"].append(
                    {"title": p_title, "prompt": p_text, "response": ans, "tps": round(tps, 1), "tokens": toks}
                )
                preview = ans.replace("\n", " ")[:110]
                print(f"    -> {tps:5.1f} tok/s ({toks} tok) | {preview}...", flush=True)
            results[tag] = model_res
        except Exception as exc:
            print(f"  [HATA] {label}: {exc}", file=sys.stderr, flush=True)
            results[tag] = {"label": label, "tag": tag, "outputs": [], "error": str(exc)}
        finally:
            unload_model(tag)

    # Markdown raporu yaz
    lines = [
        "# Faz 2: Yerel Taban Model Seçmeleri (RTX 5070 Ti 16 GB — Bake-Off Raporu)",
        "",
        "Tüm modeller `think=False`, `temperature=0.85`, `top_p=0.9`, `seed=42` ve aynı `data/curated/system_prompt.md` ile test edildi.",
        "",
        "## Hız & Durum Özeti",
        "",
        "| Model | Tag | Ortalama Hız (tok/s) | Durum |",
        "|---|---|---:|---|",
    ]
    for tag, r in results.items():
        if r["error"]:
            lines.append(f"| {r['label']} | `{tag}` | - | HATA: {r['error']} |")
        else:
            avg_tps = sum(o["tps"] for o in r["outputs"]) / max(len(r["outputs"]), 1)
            lines.append(f"| {r['label']} | `{tag}` | **{avg_tps:.1f}** | Başarılı |")

    for p_idx, (p_title, p_text) in enumerate(PROMPTS):
        lines.extend(["", "---", "", f"## {p_title}", "", f"> **Dayı:** {p_text}", ""])
        for tag, r in results.items():
            if r["error"] or p_idx >= len(r["outputs"]):
                continue
            o = r["outputs"][p_idx]
            lines.append(f"### {r['label']} (`{o['tps']} tok/s`)")
            lines.append("")
            lines.append(o["response"])
            lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[TAMAMLANDI] Rapor kaydedildi -> {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
