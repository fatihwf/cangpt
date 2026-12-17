#!/usr/bin/env python3
"""22_meromero_sabit_zirve.py — G4-MeroMero-26B-A4B üzerinde Sabit Zirve Pusulası (llama.cpp Control Vector).

Adımlar:
  1. dpo_context_meromero_peak.jsonl (96 saf zirve turu, conv 6-15) dosyasından
     uzunluğu eşitlenmiş CanGPT (+) vs MeroMero Ham (-) çiftlerini hazırlar.
  2. llama-cvector-generator.exe (--method mean, GPU -ngl 99) ile tüm katmanlar için
     Sabit Zirve Pusulası GGUF vektörünü çıkarır.
  3. llama-server.exe (--control-vector-scaled ... --control-vector-layer-range 10 20)
     üzerinden aynı 8 sabit soruda dozaj taraması yapar ve reports/eval_runs/ altına kaydeder.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_CUDA = PROJECT_ROOT / "training_outputs" / "llama_tools" / "bin_cuda"
CVEC_EXE = PROJECT_ROOT / "training_outputs" / "llama_tools" / "build_cvec_gcc" / "bin" / "llama-cvector-generator.exe"
DPO_MEROMERO = PROJECT_ROOT / "data" / "training" / "dpo_context_meromero_peak.jsonl"
DPO_MEROMERO_COLD = PROJECT_ROOT / "data" / "training" / "dpo_cold_meromero_peak.jsonl"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "data" / "curated" / "system_prompt.md"
VEC_DIR = PROJECT_ROOT / "training_outputs" / "persona_vectors"
EVAL_RUNS_DIR = PROJECT_ROOT / "reports" / "eval_runs"
REPORT_PATH = PROJECT_ROOT / "reports" / "meromero_sabit_zirve.md"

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


DEFAULT_GGUF = resolve_ollama_meromero_gguf()
SERVER_PORT = 18088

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


def extract_last_user(prompt_str: str) -> str:
    parts = prompt_str.split("<|turn>user\n")
    if len(parts) < 2:
        return ""
    return parts[-1].split("<turn|>")[0].strip()


def escape_line(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\r", "").replace("\n", "\\n")


def format_gemma4_prompt(system_prompt: str, user_text: str) -> str:
    return (
        f"<|turn>system\n{system_prompt}<turn|>\n"
        f"<|turn>user\n{user_text}<turn|>\n"
        f"<|turn>model\n<|channel>thought\n<channel|>"
    )


SHORT_SYS = "Sen CanGPT'sin — Bilmece Osman'ın samimi, kaotik, açık sözlü yapay zeka dostusun."


def prepare_cvector_files(system_prompt: str, cold: bool = False) -> tuple[Path, Path, int]:
    src_file = DPO_MEROMERO_COLD if cold else DPO_MEROMERO
    rows = [json.loads(l) for l in src_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    pos_lines: list[str] = []
    neg_lines: list[str] = []
    pos_resps: list[str] = []
    neg_resps: list[str] = []

    for r in rows:
        user_txt = extract_last_user(r["prompt"])
        chosen = r["chosen"].replace("<turn|>", "").strip()
        rejected = r["rejected"].replace("<turn|>", "").strip()
        if not user_txt or not chosen or not rejected:
            continue

        c_words = chosen.split()
        r_words = rejected.split()
        n_w = min(len(c_words), len(r_words), 80)
        if n_w < 12:
            continue
        c_trim = " ".join(c_words[:n_w])
        r_trim = " ".join(r_words[:n_w])

        if cold:
            # Sıfır sistem promptu: sadece kullanıcı sorusu -> saf CanGPT vs saf soğuk MeroMero!
            prefix = f"<|turn>user\n{user_txt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        else:
            prefix = format_gemma4_prompt(SHORT_SYS, user_txt)
        pos_lines.append(escape_line(prefix + c_trim))
        neg_lines.append(escape_line(prefix + r_trim))
        pos_resps.append(c_trim)
        neg_resps.append(r_trim)

    pat = re.compile(r"amına|siker|sikeyim|siktir|orospu|göt|yarrak|ulan|lan\b", re.I)
    p_sw = sum(len(pat.findall(x)) for x in pos_resps)
    n_sw = sum(len(pat.findall(x)) for x in neg_resps)
    print(f"[ZITLIK KONTROLÜ ({'SOĞUK' if cold else 'BAĞLAMLI'})] Argo/Küfür -> POS (CanGPT)={p_sw} vs NEG (MeroMero)={n_sw}", flush=True)

    VEC_DIR.mkdir(parents=True, exist_ok=True)
    tag = "cold" if cold else "peak"
    pos_path = VEC_DIR / f"meromero_{tag}_pos.txt"
    neg_path = VEC_DIR / f"meromero_{tag}_neg.txt"
    pos_path.write_text("\n".join(pos_lines) + "\n", encoding="utf-8")
    neg_path.write_text("\n".join(neg_lines) + "\n", encoding="utf-8")
    print(f"[VERİ HAZIR] {len(pos_lines)} eşit-uzunluklu Zirve çifti -> {pos_path.name} / {neg_path.name}", flush=True)
    return pos_path, neg_path, len(pos_lines)


def wait_server_ready(port: int, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            err_tail = (proc.stderr.read() if proc.stderr else "")[-800:]
            raise RuntimeError(f"llama-server beklenmedik şekilde kapandı (kod={proc.returncode})\n{err_tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("llama-server zaman aşımına uğradı!")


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


def run_server_eval(
    gguf_path: Path,
    cvec_path: Path,
    scale: float,
    layer_start: int,
    layer_end: int,
    system_prompt: str,
) -> list[dict[str, Any]]:
    server_exe = BIN_CUDA / "llama-server.exe"
    cmd = [
        str(server_exe),
        "-m", str(gguf_path),
        "-ngl", "99",
        "-c", "4096",
        "--port", str(SERVER_PORT),
        "--host", "127.0.0.1",
        "--no-webui",
    ]
    if abs(scale) > 1e-6:
        # Windows 'C:' sürücü harfindeki ':' karakteri FNAME:SCALE ayrıştırıcısını bozar -> göreli yol kullan!
        rel_cvec = cvec_path.relative_to(PROJECT_ROOT).as_posix()
        cmd.extend([
            "--control-vector-scaled", f"{rel_cvec}:{scale}",
            "--control-vector-layer-range", str(layer_start), str(layer_end),
        ])

    proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        wait_server_ready(SERVER_PORT, proc)
        outs: list[dict[str, Any]] = []
        for p_id, p_grp, p_title, p_text in TEST_PROMPTS:
            prompt = format_gemma4_prompt(system_prompt, p_text)
            ans, tps = query_completion(SERVER_PORT, prompt, max_tokens=320)
            outs.append({
                "id": p_id,
                "group": p_grp,
                "title": p_title,
                "prompt": p_text,
                "response": ans,
                "tps": round(tps, 1),
                "tokens": len(ans.split()),
            })
            print(f"  [{p_id}] ({len(ans.split())} kel, {tps:.1f} tok/s) | {ans.replace(chr(10), ' ')[:85]}...", flush=True)
        return outs
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        time.sleep(1.5)


def main() -> int:
    parser = argparse.ArgumentParser(description="G4-MeroMero-26B-A4B Sabit Zirve Pusulası Kurulum & Test")
    parser.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    parser.add_argument("--layer-start", type=int, default=10)
    parser.add_argument("--layer-end", type=int, default=20)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.8, 1.5, 2.5])
    parser.add_argument("--cold", action="store_true", help="Soğuk (sıfır sistem promptlu) MeroMero zıtlığı ile çıkar ve test et")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    cvec_path = VEC_DIR / ("meromero_soguk_zirve_mean.gguf" if args.cold else "meromero_sabit_zirve_mean.gguf")
    out_report = (PROJECT_ROOT / "reports" / "meromero_soguk_zirve.md") if args.cold else REPORT_PATH

    if not args.skip_extract or not cvec_path.exists():
        pos_path, neg_path, n_pairs = prepare_cvector_files(system_prompt, cold=args.cold)
        gen_exe = CVEC_EXE if CVEC_EXE.exists() else (BIN_CUDA / "llama-cvector-generator.exe")
        if not gen_exe.exists():
            raise FileNotFoundError(f"Bulunamadı: {gen_exe}")

        print(f"\n[ÇIKARIM] llama-cvector-generator (--method mean, {n_pairs} çift, AVX-512 CPU 12 thread)...", flush=True)
        t0 = time.time()
        cmd = [
            str(gen_exe),
            "-m", str(args.gguf),
            "-t", "12",
            "-c", "1024",
            "-b", "512",
            "--method", "mean",
            "--positive-file", str(pos_path),
            "--negative-file", str(neg_path),
            "-o", str(cvec_path),
        ]
        env = os.environ.copy()
        env["PATH"] = r"C:\msys64\ucrt64\bin;" + env.get("PATH", "")
        res = subprocess.run(cmd, check=False, env=env)
        if res.returncode != 0 or not cvec_path.exists():
            raise RuntimeError(f"llama-cvector-generator başarısız (kod={res.returncode})")
        print(f"[VEKTÖR HAZIR] {cvec_path} ({cvec_path.stat().st_size / 1024:.1f} KB | {time.time() - t0:.1f}s)", flush=True)

    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    all_runs: dict[float, list[dict[str, Any]]] = {}

    for idx, sc in enumerate(args.scales, start=1):
        print(f"\n================ G4-MEROMERO | SCALE = {sc:+.2f} (Katman {args.layer_start}-{args.layer_end}) ================", flush=True)
        outs = run_server_eval(args.gguf, cvec_path, sc, args.layer_start, args.layer_end, system_prompt)
        all_runs[sc] = outs

        s_tag = f"{sc:.1f}".replace(".", "_")
        prefix_name = "v7_meromero_soguk_zirve" if args.cold else "v6_meromero_zirve"
        run_name = f"{prefix_name}_s{s_tag}"
        mode_lbl = "Soğuk Zıtlık Pusulası" if args.cold else "Sabit Zirve Pusulası"
        label = (
            "v6 G4-MeroMero 26B-A4B Ham (llama.cpp s=0.0)"
            if abs(sc) < 1e-6
            else f"{'v7' if args.cold else 'v6'} G4-MeroMero 26B-A4B + {mode_lbl} (L{args.layer_start}-{args.layer_end}, s={sc:+.1f})"
        )
        run_obj = {
            "name": run_name,
            "label": label,
            "order": (50 if args.cold else 40) + idx,
            "backend": "llama.cpp-cvector",
            "model": "G4-MeroMero-26B-A4B-IQ4_XS",
            "adapter": str(cvec_path.name) if abs(sc) > 1e-6 else None,
            "steer_layers": [args.layer_start, args.layer_end],
            "scale": sc,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "outputs": outs,
        }
        (EVAL_RUNS_DIR / f"{run_name}.json").write_text(json.dumps(run_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = [
        "# G4-MeroMero-26B-A4B — Sabit Zirve Pusulası (Control Vector) Raporu",
        "",
        f"- **Model:** `G4-MeroMero-26B-A4B` (`IQ4_XS`, 30 katman, 128 uzman / 8 aktif)",
        f"- **Pusula Vektörü:** `{cvec_path.name}` (`conv 6–15`, `--method mean`, birim normlu)",
        f"- **Enjeksiyon Katmanları:** `{args.layer_start}..{args.layer_end}`",
        f"- **Test Edilen Dozajlar (`scale`):** `{args.scales}`",
        "",
    ]
    for p_idx, (_, _, p_title, p_text) in enumerate(TEST_PROMPTS):
        md.extend(["---", "", f"## {p_title}", "", f"> **Osman:** {p_text}", ""])
        for sc in args.scales:
            r = all_runs[sc][p_idx]
            md.extend([f"### `scale = {sc:+.1f}` ({r['tokens']} kelime, {r['tps']} tok/s)", "", r["response"], ""])

    out_report.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[RAPOR YAZILDI] {out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
