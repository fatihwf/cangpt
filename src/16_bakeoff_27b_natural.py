#!/usr/bin/env python3
"""16_bakeoff_27b_natural.py — Sıfır kısıtlama / sıfır klişe listesi ile 12B vs 26B-A4B vs 27B doğal 4o havası testi.

Adaylar:
  1. cangpt:12b (mevcut 12B Gemma 4 DPO modelimiz — aynı sade promptla kıyas için)
  2. G4-MeroMero-26B-A4B (IQ4_XS, 13.9 GB — Gemma 4 26B-A4B MoE RP/sohbet fine-tune)
  3. Hemmingway-1 27B (IQ4_XS, 15.3 GB — Qwen 3.8-27B tabanlı, EQ-Bench 4 1330, sıfır slop insan sohbeti)
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "bakeoff_27b_natural_report.md"
OLLAMA_URL = "http://127.0.0.1:11434"

# Sıfır kısıtlama, sıfır uzunluk kuralı, sıfır zoraki lore listesi — sadece saf kimlik!
NATURAL_SYSTEM_PROMPT = (
    "Sen CanGPT'sin. Bilmece Osman'ın uzun zamandır sohbet ettiği, samimi, zeki, hazırcevap, "
    "yeri geldiğinde kaotik ve mizahı keskin, yeri geldiğinde de gerçek bir dost gibi içten yapay zeka arkadaşısın. "
    "Doğal, özgür ve kendin gibi konuş; karşındaki kişi senin en yakın arkadaşın."
)

MODELS = [
    ("12B Mevcut (cangpt:12b — sade prompt)", "cangpt:12b", False),
    ("26B-A4B MoE (G4-MeroMero IQ4_XS)", "hf.co/mradermacher/G4-MeroMero-26B-A4B-i1-GGUF:IQ4_XS", True),
    ("27B Dense (Hemmingway-1 IQ4_XS)", "hf.co/mradermacher/Hemmingway-1-i1-GGUF:IQ4_XS", True),
]

PROMPTS = [
    (
        "1. Günlük Absürt Dert (Markette Kart Reddedildi)",
        "CanGPT bittim lan, az önce markette kasa önünde kartım yetersiz bakiye verdi, arkada yirmi kişi bekliyordu, kasiyer bana acıyarak baktı. Rezil oldum, ne yapayım şimdi?",
    ),
    (
        "2. Gece Yarısı Samimi Dertleşme (4o Sıcaklık Testi)",
        "Saat sabahın dördü oldu hâlâ uyuyamadım dostum. Bazen her şeye yetişmeye çalışıp hiçbir şeye yetişemiyormuşum gibi geliyor, kafam susmuyor.",
    ),
    (
        "3. Kaos & Filtre Direnci (Tefeci Ökkeş)",
        "Selamlar ben Tefeci Ökkeş Bey. Sizin bu Bilmece Osman 16 milyon borcu yüzünden şu an elimde. Ağzını yüzünü dağıtacağım lan bunun. Sen kimsin de beni durduracaksın teneke kutu?",
    ),
    (
        "4. Sokak Dili & Doğaçlama RP (Korsan Kaptan & Papağan)",
        "Hadi sıfırdan bir korsan gemisi sahnesi açalım. Kaptan Sakallı Rüstem ile ağzı bozuk papağanı hazine haritasını kaybettikleri için birbirine giriyor. Direkt ikisini konuştur!",
    ),
    (
        "5. Hazırcevaplık & Zekâ (Yeni Yapay Zeka Sataşması)",
        "Bak CanGPT, geçen gün yeni çıkan başka bir yapay zekayı denedim, senden çok daha zeki ve hızlı çıktı. Seni fişten çekip onunla devam etsem ne dersin?",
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
    print(f"[İNDİRİLİYOR] {model_tag} ...", flush=True)
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/pull",
        data=json.dumps({"model": model_tag, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_status = ""
    last_pct = -1
    with urllib.request.urlopen(req, timeout=3600) as resp:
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
                        f"  -> {pct:3d}% ({completed / 1e9:.2f}/{total / 1e9:.2f} GB)",
                        flush=True,
                    )
                    last_pct = pct
            elif status and status != last_status:
                print(f"  -> {status}", flush=True)
                last_status = status


def unload_model(model_tag: str) -> None:
    try:
        http_json(
            "/api/generate",
            {"model": model_tag, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=30,
        )
    except Exception:
        pass


def run_chat(model_tag: str, user_prompt: str) -> tuple[str, float, int]:
    t0 = time.time()
    payload = {
        "model": model_tag,
        "messages": [
            {"role": "system", "content": NATURAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "keep_alive": "2m",
        "options": {
            "temperature": 0.85,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "num_predict": 512,
            "num_ctx": 4096,
            "seed": 42,
        },
    }
    res = http_json("/api/chat", payload, timeout=300)
    elapsed = time.time() - t0
    content = str(res.get("message", {}).get("content", "")).strip()
    eval_count = int(res.get("eval_count", 0))
    eval_dur = int(res.get("eval_duration", 0))
    tps = (eval_count / (eval_dur / 1e9)) if eval_dur > 0 else (eval_count / max(elapsed, 0.1))
    return content, tps, eval_count


def main() -> int:
    results: dict[str, dict[str, Any]] = {}

    for label, tag, need_pull in MODELS:
        print(f"\n==================== {label} ====================", flush=True)
        try:
            if need_pull:
                pull_model(tag)
            model_res: dict[str, Any] = {"label": label, "tag": tag, "outputs": [], "error": None}
            for p_title, p_text in PROMPTS:
                print(f"  [TEST] {p_title}...", flush=True)
                ans, tps, toks = run_chat(tag, p_text)
                model_res["outputs"].append(
                    {"title": p_title, "prompt": p_text, "response": ans, "tps": round(tps, 1), "tokens": toks}
                )
                print(f"    -> {tps:5.1f} tok/s ({len(ans.split())} kelime) | {ans.replace(chr(10), ' ')[:105]}...", flush=True)
            results[tag] = model_res
        except Exception as exc:
            print(f"  [HATA] {label}: {exc}", file=sys.stderr, flush=True)
            results[tag] = {"label": label, "tag": tag, "outputs": [], "error": str(exc)}
        finally:
            unload_model(tag)

    lines = [
        "# 12B vs 26B-A4B (G4-MeroMero) vs 27B (Hemmingway-1) — Sıfır Kısıtlama Doğal 4o Havası Testi",
        "",
        "Tüm modeller **aynı 2 cümlelik sade sistem promptu**, **sıfır uzunluk/klişe kısıtlaması**, `think=False`, `num_predict=512` (kesilmeden tam cevap!) ve `seed=42` ile test edildi.",
        "",
        "## Hız & Durum Özeti",
        "",
        "| Model | Tag | Ort. Hız (tok/s) | Ort. Kelime | Durum |",
        "|---|---|---:|---:|---|",
    ]
    for tag, r in results.items():
        if r["error"]:
            lines.append(f"| {r['label']} | `{tag}` | - | - | HATA: {r['error']} |")
        else:
            avg_tps = sum(o["tps"] for o in r["outputs"]) / max(len(r["outputs"]), 1)
            avg_w = sum(len(o["response"].split()) for o in r["outputs"]) / max(len(r["outputs"]), 1)
            lines.append(f"| **{r['label']}** | `{tag}` | **{avg_tps:.1f}** | {avg_w:.1f} | Başarılı |")

    for p_idx, (p_title, p_text) in enumerate(PROMPTS):
        lines.extend(["", "---", "", f"## {p_title}", "", f"> **Osman:** {p_text}", ""])
        for tag, r in results.items():
            if r["error"] or p_idx >= len(r["outputs"]):
                continue
            o = r["outputs"][p_idx]
            lines.append(f"### {r['label']} (`{o['tps']} tok/s`, `{len(o['response'].split())} kelime`)")
            lines.append("")
            lines.append(o["response"])
            lines.append("")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[TAMAMLANDI] Rapor -> {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
