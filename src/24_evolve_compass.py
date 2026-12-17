#!/usr/bin/env python3
"""24_evolve_compass.py — CanGPT Kümülatif Evrilen Pusula Motoru.

Formül:
    v_aktif = norm(w_core * v_çekirdek + w_live * v_kümülatif)
    (w_live = min(0.30, 0.30 * n_valid / ramp_turns), w_core = 1 - w_live)

Çalışma akışı:
  1. compass_pool.jsonl havuzundan beğenilmeyenleri (disliked=true) eler.
  2. Yeni onaylı turlar için (soğuk / sıfır-prompt / pusulasız) G4-MeroMero taban cevaplarını üretir
     ve cold_cache.jsonl içine önbellekler (aynı tur bir daha üretilmez).
  3. Eşit uzunluklu CanGPT (+) vs Soğuk MeroMero (-) çiftlerinden llama-cvector-generator.exe ile
     v_kümülatif.gguf çıkarır.
  4. Çekirdek pusula (vectors/meromero_soguk_zirve_mean.gguf) ile katman bazlı birleştirip
     birim-normlu vectors/meromero_evrilen_aktif.gguf dosyasını (veya --out hedefini) yazar.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIN_CUDA = PROJECT_ROOT / "training_outputs" / "llama_tools" / "bin_cuda"
SERVER_EXE = BIN_CUDA / "llama-server.exe"
CVEC_EXE = PROJECT_ROOT / "training_outputs" / "llama_tools" / "build_cvec_gcc" / "bin" / "llama-cvector-generator.exe"

DEFAULT_CORE_CVEC = PROJECT_ROOT / "vectors" / "meromero_soguk_zirve_mean.gguf"
DEFAULT_OUT_CVEC = PROJECT_ROOT / "vectors" / "meromero_evrilen_aktif.gguf"
DEFAULT_POOL = PROJECT_ROOT / "data" / "memory" / "compass_pool.jsonl"
DEFAULT_WORK_DIR = PROJECT_ROOT / "training_outputs" / "evolve_compass"

COLD_PORT = 18091


def resolve_meromero_gguf() -> Path:
    base = Path.home() / ".ollama" / "models"
    manifest = base / "manifests" / "hf.co" / "mradermacher" / "G4-MeroMero-26B-A4B-i1-GGUF" / "IQ4_XS"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for layer in data.get("layers", []):
            if layer.get("mediaType") == "application/vnd.ollama.image.model":
                return base / "blobs" / layer["digest"].replace(":", "-")
    raise FileNotFoundError("G4-MeroMero-26B-A4B IQ4_XS GGUF Ollama manifestinde bulunamadı!")


def escape_line(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\r", "").replace("\n", "\\n")


def parse_gguf_cvec(path: Path) -> tuple[dict[str, Any], list[tuple[str, tuple[int, ...], int, int]], int, bytes]:
    """llama-cvector-generator tarafından üretilen GGUF v3 control vector dosyasını ayrıştırır."""
    buf = path.read_bytes()
    off = 0
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, off)
    off += 24
    if magic != b"GGUF" or ver != 3:
        raise ValueError(f"Beklenmeyen GGUF formatı: {magic!r} v{ver}")

    def read_str() -> str:
        nonlocal off
        (n,) = struct.unpack_from("<Q", buf, off)
        off += 8
        s = buf[off : off + n].decode("utf-8")
        off += n
        return s

    kvs: dict[str, Any] = {}
    for _ in range(n_kv):
        k = read_str()
        (vtype,) = struct.unpack_from("<I", buf, off)
        off += 4
        if vtype == 8:
            v: Any = read_str()
        elif vtype == 4:
            (v,) = struct.unpack_from("<I", buf, off)
            off += 4
        elif vtype == 5:
            (v,) = struct.unpack_from("<i", buf, off)
            off += 4
        else:
            raise ValueError(f"Desteklenmeyen GGUF KV tipi: {vtype} ({k})")
        kvs[k] = v

    tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = read_str()
        (ndim,) = struct.unpack_from("<I", buf, off)
        off += 4
        dims = struct.unpack_from(f"<{ndim}Q", buf, off)
        off += 8 * ndim
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors.append((name, dims, ttype, toff))

    align = 32
    data_start = ((off + align - 1) // align) * align
    return kvs, tensors, data_start, buf


def blend_gguf_cvectors(
    core_path: Path,
    cumul_path: Path,
    out_path: Path,
    w_core: float,
    w_live: float,
    report_layers: tuple[int, int] = (10, 20),
) -> dict[str, Any]:
    """İki eş-mimarili GGUF control vector dosyasını katman bazlı birim-normlu harmanlar."""
    c_kvs, c_tensors, c_ds, c_buf = parse_gguf_cvec(core_path)
    l_kvs, l_tensors, l_ds, l_buf = parse_gguf_cvec(cumul_path)

    if len(c_tensors) != len(l_tensors):
        raise ValueError(f"Katman sayısı uyuşmuyor: core={len(c_tensors)} vs cumul={len(l_tensors)}")

    l_map = {name: (dims, ttype, toff) for name, dims, ttype, toff in l_tensors}
    out_buf = bytearray(c_buf)

    cos_core_cumul_all: list[float] = []
    shift_deg_active: list[float] = []
    per_layer: dict[str, dict[str, float]] = {}

    for name, dims, ttype, toff in c_tensors:
        if ttype != 0:
            raise ValueError(f"Beklenmeyen tensör tipi (F32 bekleniyor): {name} ttype={ttype}")
        count = int(dims[0])
        l_dims, _, l_toff = l_map[name]
        if int(l_dims[0]) != count:
            raise ValueError(f"Boyut uyuşmazlığı ({name}): {dims} vs {l_dims}")

        v_c = np.frombuffer(c_buf, dtype=np.float32, count=count, offset=c_ds + toff).copy()
        v_l = np.frombuffer(l_buf, dtype=np.float32, count=count, offset=l_ds + l_toff).copy()

        nc = float(np.linalg.norm(v_c))
        nl = float(np.linalg.norm(v_l))
        if nc > 1e-8:
            v_c /= nc
        if nl > 1e-8:
            v_l /= nl

        cos_cl = float(np.clip(np.dot(v_c, v_l), -1.0, 1.0))
        v_blend = w_core * v_c + w_live * v_l
        nb = float(np.linalg.norm(v_blend))
        if nb > 1e-8:
            v_blend = (v_blend / nb).astype(np.float32)
        else:
            v_blend = v_c.astype(np.float32)

        cos_cb = float(np.clip(np.dot(v_c, v_blend), -1.0, 1.0))
        deg_shift = math.degrees(math.acos(cos_cb))

        raw_bytes = v_blend.tobytes()
        out_buf[c_ds + toff : c_ds + toff + len(raw_bytes)] = raw_bytes

        m = re.search(r"(\d+)$", name)
        layer_idx = int(m.group(1)) if m else -1
        if report_layers[0] <= layer_idx <= report_layers[1]:
            cos_core_cumul_all.append(cos_cl)
            shift_deg_active.append(deg_shift)
            per_layer[name] = {
                "cos_core_cumul": round(cos_cl, 4),
                "shift_deg": round(deg_shift, 2),
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out_buf))
    return {
        "layer_count": len(c_tensors),
        "model_hint": c_kvs.get("controlvector.model_hint", "unknown"),
        "w_core": round(w_core, 4),
        "w_live": round(w_live, 4),
        "mean_cos_core_cumul_L10_20": round(float(np.mean(cos_core_cumul_all)) if cos_core_cumul_all else 0.0, 4),
        "mean_shift_deg_L10_20": round(float(np.mean(shift_deg_active)) if shift_deg_active else 0.0, 2),
        "per_layer_L10_20": per_layer,
    }


def start_cold_llama_server(gguf_path: Path, port: int = COLD_PORT) -> subprocess.Popen:
    """Pusulasız (soğuk) geçici llama-server başlatır."""
    cmd = [
        str(SERVER_EXE),
        "-m", str(gguf_path),
        "-ngl", "99",
        "-c", "2048",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--port", str(port),
        "--host", "127.0.0.1",
        "--no-webui",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "")[-800:]
            raise RuntimeError(f"Soğuk llama-server başlatılamadı (kod={proc.returncode})\n{err}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"[SOĞUK SUNUCU] Hazır ({time.time() - t0:.1f}s) -> port {port}", flush=True)
                    return proc
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("Soğuk llama-server zaman aşımına uğradı!")


def stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def generate_cold_reply(port: int, user_text: str, max_tokens: int = 180) -> str:
    prompt = f"<|turn>user\n{user_text}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
        "seed": 42,
        "stop": ["<turn|>", "<|turn>", "<eos>"],
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        txt = (json.loads(resp.read().decode("utf-8")).get("content") or "").strip()
    return re.sub(r"<\|channel>thought.*?<channel\|>", "", txt, flags=re.DOTALL).strip()


def load_pool(pool_path: Path) -> tuple[list[dict[str, Any]], int]:
    """compass_pool.jsonl dosyasını okur; turn_id bazlı son durumu alır ve disliked=True olanları eler."""
    if not pool_path.exists():
        return [], 0
    latest: dict[str, dict[str, Any]] = {}
    for line in pool_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        tid = obj.get("turn_id")
        if tid:
            latest[tid] = obj
    valid: list[dict[str, Any]] = []
    n_disliked = 0
    for obj in latest.values():
        if obj.get("disliked"):
            n_disliked += 1
            continue
        if len((obj.get("assistant") or "").split()) >= 12 and (obj.get("user") or "").strip():
            valid.append(obj)
    return valid, n_disliked


def main() -> int:
    parser = argparse.ArgumentParser(description="CanGPT Kümülatif Evrilen Pusula Güncelleyici")
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL, help="compass_pool.jsonl yolu")
    parser.add_argument("--core", type=Path, default=DEFAULT_CORE_CVEC, help="Değişmez çekirdek pusula GGUF")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_CVEC, help="Üretilecek aktif evrilen pusula GGUF")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Ara dosyalar ve soğuk önbellek dizini")
    parser.add_argument("--min-turns", type=int, default=8, help="Evrim için gereken minimum onaylı tur sayısı")
    parser.add_argument("--max-live-weight", type=float, default=0.30, help="Kümülatif canlı vektör tavan ağırlığı (varsayılan 0.30)")
    parser.add_argument("--ramp-turns", type=int, default=20, help="Tam 0.30 ağırlığına ulaşılacak tur sayısı")
    parser.add_argument("--threads", type=int, default=12, help="llama-cvector-generator CPU thread sayısı")
    args = parser.parse_args()

    if not args.core.exists():
        raise FileNotFoundError(f"Çekirdek pusula bulunamadı: {args.core}")

    valid_turns, n_disliked = load_pool(args.pool)
    print(f"[HAVUZ] {args.pool} -> {len(valid_turns)} onaylı tur | {n_disliked} elenen (👎)", flush=True)
    if len(valid_turns) < args.min_turns:
        print(f"[ATLANDI] Evrim için en az {args.min_turns} onaylı tur gerekiyor (mevcut: {len(valid_turns)}).", flush=True)
        return 0

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.work_dir / "cold_cache.jsonl"
    cold_cache: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cold_cache[obj["turn_id"]] = obj["cold_reply"]

    missing = [t for t in valid_turns if t["turn_id"] not in cold_cache]
    gguf_path = resolve_meromero_gguf()

    if missing:
        print(f"[SOĞUK TABAN] {len(missing)} yeni tur için sıfır-prompt MeroMero cevapları üretiliyor...", flush=True)
        proc = start_cold_llama_server(gguf_path, port=COLD_PORT)
        try:
            with cache_path.open("a", encoding="utf-8") as cf:
                for i, tr in enumerate(missing, 1):
                    cold_ans = generate_cold_reply(COLD_PORT, tr["user"])
                    cold_cache[tr["turn_id"]] = cold_ans
                    cf.write(json.dumps({"turn_id": tr["turn_id"], "cold_reply": cold_ans}, ensure_ascii=False) + "\n")
                    cf.flush()
                    print(f"  [{i}/{len(missing)}] {tr['turn_id']} ({len(cold_ans.split())} kel)", flush=True)
        finally:
            stop_proc(proc)
            time.sleep(1.0)
    else:
        print(f"[SOĞUK TABAN] Tüm {len(valid_turns)} tur önbellekte mevcut.", flush=True)

    # Eşit uzunluklu Soğuk Zıtlık çiftleri hazırla
    pos_lines: list[str] = []
    neg_lines: list[str] = []
    pos_texts: list[str] = []
    neg_texts: list[str] = []
    for tr in valid_turns:
        u = tr["user"].strip()
        pos_w = tr["assistant"].strip().split()
        neg_w = cold_cache.get(tr["turn_id"], "").strip().split()
        n_w = min(len(pos_w), len(neg_w), 80)
        if n_w < 10:
            continue
        p_trim = " ".join(pos_w[:n_w])
        n_trim = " ".join(neg_w[:n_w])
        prefix = f"<|turn>user\n{u}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        pos_lines.append(escape_line(prefix + p_trim))
        neg_lines.append(escape_line(prefix + n_trim))
        pos_texts.append(p_trim)
        neg_texts.append(n_trim)

    if len(pos_lines) < args.min_turns:
        print(f"[ATLANDI] Yeterli eşleşen çift yok ({len(pos_lines)} < {args.min_turns}).", flush=True)
        return 0

    pat = re.compile(r"amına|siker|sikeyim|siktir|orospu|göt|yarrak|ulan|lan\b", re.I)
    p_sw = sum(len(pat.findall(x)) for x in pos_texts)
    n_sw = sum(len(pat.findall(x)) for x in neg_texts)
    print(f"[ZITLIK KONTROLÜ] {len(pos_lines)} çift | Argo/Küfür -> CANLI POS={p_sw} vs SOĞUK NEG={n_sw}", flush=True)

    pos_file = args.work_dir / "live_pos.txt"
    neg_file = args.work_dir / "live_neg.txt"
    cumul_gguf = args.work_dir / "v_kumulatif.gguf"
    pos_file.write_text("\n".join(pos_lines) + "\n", encoding="utf-8")
    neg_file.write_text("\n".join(neg_lines) + "\n", encoding="utf-8")

    gen_exe = CVEC_EXE if CVEC_EXE.exists() else (BIN_CUDA / "llama-cvector-generator.exe")
    if not gen_exe.exists():
        raise FileNotFoundError(f"Bulunamadı: {gen_exe}")

    print(f"[ÇIKARIM] v_kümülatif çıkarılıyor ({len(pos_lines)} çift, {args.threads} CPU thread)...", flush=True)
    t0 = time.time()
    cmd = [
        str(gen_exe),
        "-m", str(gguf_path),
        "-t", str(args.threads),
        "-c", "1024",
        "-b", "512",
        "--method", "mean",
        "--positive-file", str(pos_file),
        "--negative-file", str(neg_file),
        "-o", str(cumul_gguf),
    ]
    env = os.environ.copy()
    env["PATH"] = r"C:\msys64\ucrt64\bin;" + env.get("PATH", "")
    res = subprocess.run(cmd, check=False, env=env)
    if res.returncode != 0 or not cumul_gguf.exists():
        raise RuntimeError(f"llama-cvector-generator başarısız (kod={res.returncode})")
    print(f"[v_kümülatif HAZIR] {cumul_gguf.name} ({time.time() - t0:.1f}s)", flush=True)

    # Kümülatif güvenli harmanlama: max 0.30 canlı ağırlık + min 0.70 değişmez çekirdek
    w_live = min(args.max_live_weight, args.max_live_weight * (len(pos_lines) / max(args.ramp_turns, 1)))
    w_core = 1.0 - w_live

    stats = blend_gguf_cvectors(args.core, cumul_gguf, args.out, w_core=w_core, w_live=w_live)
    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pool_path": str(args.pool),
        "core_cvec": str(args.core.name),
        "out_cvec": str(args.out.name),
        "n_valid_turns": len(pos_lines),
        "n_disliked_excluded": n_disliked,
        "pos_slang_count": p_sw,
        "neg_slang_count": n_sw,
        **stats,
    }
    meta_path = args.work_dir / "evolve_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[EVRİLEN PUSULA HAZIR] {args.out}\n"
        f"  Ağırlık      : {w_core*100:.1f}% Çekirdek + {w_live*100:.1f}% Kümülatif ({len(pos_lines)} onaylı, {n_disliked} elenen)\n"
        f"  L10-20 Cos   : {stats['mean_cos_core_cumul_L10_20']:.4f} (Çekirdek vs Canlı hizalanması)\n"
        f"  L10-20 Sapma : {stats['mean_shift_deg_L10_20']:.2f}° (Çekirdekten kontrollü evrim açısı)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
