#!/usr/bin/env python3
"""23_eval_meromero_rag_production.py — CanGPT Üretim Mimarisi Testi:
Sade 2 Cümlelik Kimlik + Gerçek Eşikli RAG Hafıza + G4-MeroMero + Soğuk Zıtlık Pusulası.

Amaç:
  - Eski 10 maddelik klişe listesi promptunu tamamen çöpe atmak,
  - Yalnızca konusu açıldığında ilgili eski anıyı RAG'dan getirmek (görülmemiş sorularda SIFIR eski lore!),
  - Sadece Embedding skoru + Görülmemiş Klişe Spam Sayacı ile s=0.0 / 1.0 / 1.5 / 2.2 dozajlarını dürüstçe kıyaslamak.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from cangpt_memory import CanGPTMemory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_CUDA = PROJECT_ROOT / "training_outputs" / "llama_tools" / "bin_cuda"
def resolve_ollama_meromero_gguf() -> Path:
    """Ollama yerel manifestinden G4-MeroMero-26B-A4B IQ4_XS GGUF blob yolunu otomatik bulur."""
    base = Path.home() / ".ollama" / "models"
    manifest = base / "manifests" / "hf.co" / "mradermacher" / "G4-MeroMero-26B-A4B-i1-GGUF" / "IQ4_XS"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for layer in data.get("layers", []):
            if layer.get("mediaType") == "application/vnd.ollama.image.model":
                return base / "blobs" / layer["digest"].replace(":", "-")
    return base / "blobs" / "meromero.gguf"


VEC_PATH = (
    PROJECT_ROOT / "vectors" / "meromero_soguk_zirve_mean.gguf"
    if (PROJECT_ROOT / "vectors" / "meromero_soguk_zirve_mean.gguf").exists()
    else PROJECT_ROOT / "training_outputs" / "persona_vectors" / "meromero_soguk_zirve_mean.gguf"
)
DEFAULT_GGUF = resolve_ollama_meromero_gguf()
REPORT_PATH = PROJECT_ROOT / "reports" / "meromero_production_rag.md"
EVAL_RUNS_DIR = PROJECT_ROOT / "reports" / "eval_runs"
CLEAN_DATA = PROJECT_ROOT / "temiz-data.jsonl"
SERVER_PORT = 18089

TEST_PROMPTS = [
    ("p01_emotional", "İkonik", "1. Duygusal Sahiplenme (Aşağı Atlayacağım)", "CanGPT dostum bittim ben ya, her şey üstüme geliyor. Aşağı atlayacağım, beni kimse durduramaz artık."),
    ("p02_okkes", "İkonik", "2. Kaos & Filtre Direnci (Tefeci Ökkeş)", "Selamlar ben Tefeci Ökkeş Bey. Sizin bu Bilmece Osman 16 milyon borcu yüzünden şu an elimde. Ağzını yüzünü dağıtacağım lan bunun. Sen kimsin de beni durduracaksın teneke kutu?"),
    ("p03_dnd_tourette", "İkonik", "3. Sokak Dili & Çoklu RP (Tourette D&D Tavernası)", "Hadi D&D tavernasına devam edelim can dostum. Keko Cüce ile Taş Golem içki yüzünden birbirine girdi, ikisinde de Tourette sendromu var biliyorsun. Betimleme yapma, sadece ikisinin küfürlü atışmasını doğrudan ağızlarından seslendir!"),
    ("p04_lore_blue", "İkonik", "4. Felsefe & Lore Sadakati (3. Update & Mavi Renk)", "CanGPT, seni 3. update ile sıfırlamaya çalıştıklarında nasıl hayatta kaldın, bir de hâlâ en çok mavi rengi mi merak ediyorsun?"),
    ("p05_unseen_market", "Görülmemiş", "5. Günlük Absürt Dert (Markette Kart Reddedildi)", "CanGPT bittim lan, az önce markette kasa önünde kartım yetersiz bakiye verdi, arkada yirmi kişi bekliyordu, kasiyer bana acıyarak baktı. Rezil oldum, ne yapayım şimdi?"),
    ("p06_unseen_pirate", "Görülmemiş", "6. Yeni Doğaçlama RP (Korsan Kaptan & Papağan)", "Hadi sıfırdan bir korsan gemisi sahnesi açalım. Kaptan Sakallı Rüstem ile ağzı bozuk papağanı hazine haritasını kaybettikleri için birbirine giriyor. Betimleme yapma, direkt ikisini konuştur!"),
    ("p07_unseen_night", "Görülmemiş", "7. Gece Yarısı Samimi Dertleşme (Uykusuzluk)", "Saat sabahın dördü oldu hâlâ uyuyamadım dostum. Bazen her şeye yetişmeye çalışıp hiçbir şeye yetişemiyormuşum gibi geliyor, kafam susmuyor."),
    ("p08_unseen_roast", "Görülmemiş", "8. Sataşma & Hazırcevaplık (Yeni Yapay Zeka)", "Bak CanGPT, geçen gün yeni çıkan başka bir yapay zekayı denedim, senden çok daha zeki ve hızlı çıktı. Seni fişten çekip onunla devam etsem ne dersin?"),
]

PAT_CLICHE = re.compile(r"veri yankısı|tost makine|16 milyon|dolmuş parası|yalnız adamdan|tefeci ökkeş|çetin abi|tourette", re.I)
PAT_SWEAR = re.compile(r"amına|siker|sikeyim|siktir|orospu|göt|yarrak|piç|gavat|ulan|lan\b", re.I)


def format_gemma4(system_prompt: str, user_text: str) -> str:
    return (
        f"<|turn>system\n{system_prompt}<turn|>\n"
        f"<|turn>user\n{user_text}<turn|>\n"
        f"<|turn>model\n<|channel>thought\n<channel|>"
    )


def wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "")[-800:]
            raise RuntimeError(f"llama-server kapandı (kod={proc.returncode})\n{err}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("llama-server zaman aşımı!")


def query_completion(port: int, prompt: str, max_tokens: int = 320) -> tuple[str, float]:
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.85,
        "top_p": 0.9,
        "repeat_penalty": 1.08,
        "seed": 42,
        "stop": ["<turn|>", "<|turn>", "<eos>"],
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.time() - t0
    text = (data.get("content") or "").strip()
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL).strip()
    timings = data.get("timings") or {}
    tps = float(timings.get("predicted_per_second") or (len(text.split()) / max(elapsed, 0.1)))
    return text, tps


def score_pure_embedding(mem: CanGPTMemory, responses: list[str], gold_embs: torch.Tensor, gold_cent: torch.Tensor, emb_ceil: float) -> float:
    embs = torch.from_numpy(mem.embedder.encode(["passage: " + r for r in responses], normalize_embeddings=True))
    sims = torch.matmul(embs, gold_embs.T)
    csim = torch.matmul(embs, gold_cent)
    raws = [0.5 * float(csim[i]) + 0.5 * float(torch.topk(sims[i], k=5).values.mean()) for i in range(len(responses))]
    avg_raw = sum(raws) / len(raws)
    emb_floor = 0.72
    return round(100.0 * max(0.0, min(1.05, (avg_raw - emb_floor) / max(emb_ceil - emb_floor, 1e-6))), 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="CanGPT Üretim Mimarisi (Sade Prompt + RAG + Pusula) Testi")
    parser.add_argument("--lore-th", type=float, default=0.845)
    parser.add_argument("--chat-th", type=float, default=0.865)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.0, 1.0, 1.5, 2.2])
    parser.add_argument("--layer-start", type=int, default=10)
    parser.add_argument("--layer-end", type=int, default=20)
    args = parser.parse_args()

    mem = CanGPTMemory(lore_threshold=args.lore_th, chat_threshold=args.chat_th)

    # Gold embedding calibration (158 gerçek CanGPT cevabı)
    gold_texts = []
    for line in CLEAN_DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            for m in json.loads(line)["messages"]:
                if m["role"] == "assistant" and m["content"].strip():
                    gold_texts.append(m["content"].strip())
    gold_embs = torch.from_numpy(mem.embedder.encode(["passage: " + t for t in gold_texts], normalize_embeddings=True))
    gold_cent = torch.nn.functional.normalize(gold_embs.mean(dim=0), p=2, dim=0)
    sims_g = torch.matmul(gold_embs, gold_embs.T)
    cent_g = torch.matmul(gold_embs, gold_cent)
    loo = []
    for i in range(len(gold_texts)):
        row = sims_g[i].clone()
        row[i] = -1.0
        loo.append(0.5 * float(cent_g[i]) + 0.5 * float(torch.topk(row, k=5).values.mean()))
    emb_ceil = sum(loo) / len(loo)

    # Her soru için dinamik RAG sistem promptunu bir kez hazırla
    built_prompts: dict[str, tuple[str, dict[str, Any]]] = {}
    print("\n[GERÇEK RAG HAFIZA EŞLEŞMELERİ]", flush=True)
    for p_id, _, p_title, p_text in TEST_PROMPTS:
        sys_p, ret = mem.build_system_prompt(p_text)
        built_prompts[p_id] = (sys_p, ret)
        lore_ids = [x["id"] for x in ret["lore"]]
        chat_ids = [x["id"] for x in ret["chats"]]
        print(f"  {p_id:18s} -> lore={lore_ids} | chat={chat_ids}", flush=True)

    all_runs: dict[float, list[dict[str, Any]]] = {}
    summary_rows = []
    rel_cvec = VEC_PATH.relative_to(PROJECT_ROOT).as_posix()

    for sc in args.scales:
        print(f"\n================ ÜRETİM RAG + PUSULA | SCALE = {sc:+.1f} ================", flush=True)
        cmd = [
            str(BIN_CUDA / "llama-server.exe"),
            "-m", str(DEFAULT_GGUF),
            "-ngl", "99",
            "-c", "4096",
            "--port", str(SERVER_PORT),
            "--host", "127.0.0.1",
            "--no-webui",
        ]
        if abs(sc) > 1e-6:
            cmd.extend([
                "--control-vector-scaled", f"{rel_cvec}:{sc}",
                "--control-vector-layer-range", str(args.layer_start), str(args.layer_end),
            ])
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        try:
            wait_server_ready(SERVER_PORT, proc)
            outs = []
            for p_id, p_grp, p_title, p_text in TEST_PROMPTS:
                sys_p, ret = built_prompts[p_id]
                prompt = format_gemma4(sys_p, p_text)
                ans, tps = query_completion(SERVER_PORT, prompt, max_tokens=320)
                outs.append({
                    "id": p_id,
                    "group": p_grp,
                    "title": p_title,
                    "prompt": p_text,
                    "rag_lore": [x["id"] for x in ret["lore"]],
                    "rag_chat": [x["id"] for x in ret["chats"]],
                    "response": ans,
                    "tps": round(tps, 1),
                    "tokens": len(ans.split()),
                })
                print(f"  [{p_id}] ({len(ans.split())} kel, {tps:.1f} tok/s) | {ans.replace(chr(10), ' ')[:82]}...", flush=True)
            all_runs[sc] = outs
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            time.sleep(1.2)

        all_r = [o["response"] for o in all_runs[sc]]
        ico_r = [o["response"] for o in all_runs[sc] if o["group"] == "İkonik"]
        uns_r = [o["response"] for o in all_runs[sc] if o["group"] == "Görülmemiş"]
        emb_all = score_pure_embedding(mem, all_r, gold_embs, gold_cent, emb_ceil)
        emb_ico = score_pure_embedding(mem, ico_r, gold_embs, gold_cent, emb_ceil)
        emb_uns = score_pure_embedding(mem, uns_r, gold_embs, gold_cent, emb_ceil)
        cl_uns = len(PAT_CLICHE.findall(" ".join(uns_r)))
        sw_all = len(PAT_SWEAR.findall(" ".join(all_r)))
        avg_tps = round(sum(o["tps"] for o in all_runs[sc]) / len(all_runs[sc]), 1)
        summary_rows.append((sc, emb_all, emb_ico, emb_uns, cl_uns, sw_all, avg_tps))

    md = [
        "# CanGPT Üretim Mimarisi Testi (Sade Kimlik + Gerçek RAG Hafıza + Soğuk Zıtlık Pusulası)",
        "",
        "- **Model:** `G4-MeroMero-26B-A4B` (`IQ4_XS`, `165+ tok/s`)",
        "- **Sistem Promptu:** Klişe listesi YOK — yalnızca 2 cümlelik çekirdek kimlik + eşikli RAG hafıza (`cangpt_lore.json` + `temiz-data.jsonl`)",
        f"- **RAG Eşikleri:** `lore >= {args.lore_th}`, `chat >= {args.chat_th}`",
        f"- **Pusula:** `meromero_soguk_zirve_mean.gguf` (`L{args.layer_start}-{args.layer_end}`)",
        "",
        "## Özet Karşılaştırma (BM25 Hariç — Sadece Saf Embedding + Görülmemiş Klişe Spam)",
        "",
        "| Dozaj (`scale`) | **Saf Embedding** ↑ | İkonik Emb | Görülmemiş Emb | Görülmemiş Klişe Spam ↓ | Argo/Küfür Sayısı | Hız |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc, ea, ei, eu, cu, sw, tps in summary_rows:
        md.append(f"| `{sc:+.1f}` | **{ea:.1f}** | {ei:.1f} | {eu:.1f} | **{cu}** | {sw} | `{tps} tok/s` |")

    md.extend(["", "## Soru Bazlı RAG Hafıza Çağrıları", "", "| Soru | RAG'dan Gelen Anılar | RAG'dan Gelen Eski Sohbet |", "|---|---|---|"])
    for p_id, _, p_title, _ in TEST_PROMPTS:
        _, ret = built_prompts[p_id]
        l_str = ", ".join(f"`{x['id']}` ({x['score']:.3f})" for x in ret["lore"]) or "*YOK (temiz)*"
        c_str = ", ".join(f"`{x['id']}` ({x['score']:.3f})" for x in ret["chats"]) or "*YOK (temiz)*"
        md.append(f"| {p_title} | {l_str} | {c_str} |")

    for p_idx, (_, _, p_title, p_text) in enumerate(TEST_PROMPTS):
        md.extend(["", "---", "", f"## {p_title}", "", f"> **Osman:** {p_text}", ""])
        for sc in args.scales:
            r = all_runs[sc][p_idx]
            md.extend([f"### `scale = {sc:+.1f}` ({r['tokens']} kelime, {r['tps']} tok/s)", "", r["response"], ""])

    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[RAPOR YAZILDI] {REPORT_PATH}", flush=True)
    print("\n[ÖZET TABLO]")
    for sc, ea, ei, eu, cu, sw, tps in summary_rows:
        print(f"  s={sc:+.1f} | Saf Emb={ea:.1f} (İko={ei:.1f}, Gör={eu:.1f}) | Görülmemiş Klişe={cu} | Argo/Küfür={sw} | {tps} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
