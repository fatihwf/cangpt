#!/usr/bin/env python3
"""app/cangpt_server.py — CanGPT Yerel Sohbet Sunucusu (FastAPI + llama.cpp CUDA Control Vector + Hibrit RAG).

Çalıştırma:
    python app/cangpt_server.py
Tarayıcı:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator

# Windows (pythonw / log dosyası yönlendirmesi) Türkçe karakterlerde cp1252 çökmesini önle
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from memory_store import HybridMemoryStore  # noqa: E402
from voice_engine import ZeroVramVoiceEngine  # noqa: E402

# Taşınabilir paket (runtime/) varsa önce HF önbelleğini oraya yönlendir
PORTABLE_HF_CACHE = PROJECT_ROOT / "runtime" / "hf_cache"
if PORTABLE_HF_CACHE.exists():
    os.environ.setdefault("HF_HOME", str(PORTABLE_HF_CACHE))

PORTABLE_BIN_CUDA = PROJECT_ROOT / "runtime" / "llama_cuda"
DEV_BIN_CUDA = PROJECT_ROOT / "training_outputs" / "llama_tools" / "bin_cuda"
BIN_CUDA = PORTABLE_BIN_CUDA if (PORTABLE_BIN_CUDA / "llama-server.exe").exists() else DEV_BIN_CUDA
SERVER_EXE = BIN_CUDA / "llama-server.exe"
PORTABLE_GGUF_PATH = PROJECT_ROOT / "runtime" / "models" / "G4-MeroMero-26B-A4B.i1-IQ4_XS.gguf"
CORE_CVEC_PATH = PROJECT_ROOT / "vectors" / "meromero_soguk_zirve_mean.gguf"
EVOLVED_CVEC_PATH = PROJECT_ROOT / "vectors" / "meromero_evrilen_aktif.gguf"
STATIC_INDEX = APP_DIR / "static" / "index.html"
SANDBOX_MEMORY_DIR = PROJECT_ROOT / "data" / "memory_test"

LLAMA_PORT = int(os.environ.get("CANGPT_LLAMA_PORT", "18089"))
APP_PORT = int(os.environ.get("CANGPT_PORT", "8000"))
CVEC_SCALE = 1.5
CVEC_LAYERS = (10, 20)

llama_proc: subprocess.Popen | None = None
memory_store: HybridMemoryStore | None = None
sandbox_store: HybridMemoryStore | None = None
voice_engine: ZeroVramVoiceEngine | None = None
active_cvec_path: Path = CORE_CVEC_PATH
gpu_profile_label: str = "unknown"


def detect_gpu_llama_profile(reserve_tts_vram: bool = True) -> tuple[int, int, str]:
    """GPU VRAM'ini ölçüp LLM + Anka-Arbor LoRA (~2.1 GB pik) için 8/12/16 GB taşmasız (-ngl, -c) seçer."""
    env_ngl = os.environ.get("CANGPT_NGL", "").strip()
    env_ctx = os.environ.get("CANGPT_CTX", "").strip()
    if env_ngl and env_ctx:
        return int(env_ngl), int(env_ctx), f"env (ngl={env_ngl}, ctx={env_ctx})"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        total_mib = int(out.strip())
    except Exception:
        total_mib = 12288

    if reserve_tts_vram:
        if total_mib >= 15500:
            return 25, 4096, f"16GB+ Sesli Mod ({total_mib} MiB | ngl=25, ctx=4096 + 2.1GB TTS payı)"
        if total_mib >= 11000:
            return 18, 4096, f"12GB Sesli Mod ({total_mib} MiB | ngl=18, ctx=4096 + 2.1GB TTS payı)"
        return 10, 4096, f"8GB Sesli Mod ({total_mib} MiB | ngl=10, ctx=4096 + 2.1GB TTS payı)"

    if total_mib >= 15500:
        return 99, 8192, f"16GB+ Yalnız Metin ({total_mib} MiB | ngl=99, ctx=8192)"
    if total_mib >= 11000:
        return 24, 4096, f"12GB Yalnız Metin ({total_mib} MiB | ngl=24, ctx=4096)"
    return 15, 4096, f"8GB Yalnız Metin ({total_mib} MiB | ngl=15, ctx=4096)"


def resolve_active_cvec() -> tuple[Path, str]:
    """Varsa evrilen pusulayı (meromero_evrilen_aktif.gguf), yoksa çekirdek pusulayı seçer."""
    override = os.environ.get("CANGPT_CVEC_PATH", "").strip()
    if override:
        p = Path(override)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.exists():
            return p, "override"
    if EVOLVED_CVEC_PATH.exists():
        return EVOLVED_CVEC_PATH, "evrilen"
    return CORE_CVEC_PATH, "cekirdek"


def get_store(sandbox: bool = False) -> HybridMemoryStore:
    """sandbox=True ise gerçek hafızaya dokunmayan izole data/memory_test/ deposunu döndürür."""
    global sandbox_store
    assert memory_store is not None
    if not sandbox:
        return memory_store
    if sandbox_store is None:
        sandbox_store = HybridMemoryStore(memory_dir=SANDBOX_MEMORY_DIR, embedder=memory_store.embedder)
        print(f"[TEST HAFIZA] İzole sandbox açıldı -> {SANDBOX_MEMORY_DIR}", flush=True)
    return sandbox_store


def resolve_meromero_gguf() -> Path:
    env_gguf = os.environ.get("CANGPT_GGUF_PATH", "").strip()
    if env_gguf and Path(env_gguf).exists():
        return Path(env_gguf)
    if PORTABLE_GGUF_PATH.exists():
        return PORTABLE_GGUF_PATH
    base = Path.home() / ".ollama" / "models"
    manifest = base / "manifests" / "hf.co" / "mradermacher" / "G4-MeroMero-26B-A4B-i1-GGUF" / "IQ4_XS"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for layer in data.get("layers", []):
            if layer.get("mediaType") == "application/vnd.ollama.image.model":
                return base / "blobs" / layer["digest"].replace(":", "-")
    raise FileNotFoundError(
        f"G4-MeroMero-26B-A4B IQ4_XS GGUF bulunamadı! ({PORTABLE_GGUF_PATH} veya Ollama manifesti)"
    )


def unload_ollama_if_running() -> None:
    """VRAM çakışmasını önlemek için Ollama'da yüklü model varsa boşaltır."""
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=2) as r:
            models = json.loads(r.read().decode("utf-8")).get("models", [])
        for m in models:
            name = m.get("name")
            if name:
                p = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
                u = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=p,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(u, timeout=10):
                    pass
    except Exception:
        pass


def start_llama_server() -> subprocess.Popen:
    global active_cvec_path, gpu_profile_label
    unload_ollama_if_running()
    gguf_path = resolve_meromero_gguf()
    if not SERVER_EXE.exists():
        raise FileNotFoundError(f"llama-server.exe bulunamadı: {SERVER_EXE}")
    cvec_path, cvec_mode = resolve_active_cvec()
    if not cvec_path.exists():
        raise FileNotFoundError(f"Pusula vektörü bulunamadı: {cvec_path}")
    active_cvec_path = cvec_path
    has_tts = bool(voice_engine and voice_engine.tts_ready())
    ngl, ctx_size, gpu_profile_label = detect_gpu_llama_profile(reserve_tts_vram=has_tts)

    rel_cvec = cvec_path.relative_to(PROJECT_ROOT).as_posix()
    cmd = [
        str(SERVER_EXE),
        "-m", str(gguf_path),
        "-ngl", str(ngl),
        "-c", str(ctx_size),
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--port", str(LLAMA_PORT),
        "--host", "127.0.0.1",
        "--no-webui",
        "--control-vector-scaled", f"{rel_cvec}:{CVEC_SCALE}",
        "--control-vector-layer-range", str(CVEC_LAYERS[0]), str(CVEC_LAYERS[1]),
    ]
    print(f"[LLAMA-SERVER] Başlatılıyor ({cvec_mode} | {gpu_profile_label}): G4-MeroMero + {rel_cvec}:{CVEC_SCALE} (L{CVEC_LAYERS[0]}-{CVEC_LAYERS[1]})", flush=True)
    popen_kwargs: dict[str, Any] = {
        "cwd": str(PROJECT_ROOT),
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    proc = subprocess.Popen(cmd, **popen_kwargs)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            err = (proc.stderr.read() if proc.stderr else "")[-800:]
            raise RuntimeError(f"llama-server başlatılamadı (kod={proc.returncode})\n{err}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"[LLAMA-SERVER] Hazır ({time.time() - t0:.1f}s) -> http://127.0.0.1:{LLAMA_PORT}", flush=True)
                    return proc
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("llama-server zaman aşımına uğradı!")


def stop_llama_server() -> None:
    global llama_proc
    if llama_proc is not None:
        llama_proc.terminate()
        try:
            llama_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            llama_proc.kill()
            llama_proc.wait(timeout=5)
        llama_proc = None
        print("[LLAMA-SERVER] Temizce kapatıldı, VRAM boşaltıldı.", flush=True)


def summarize_turns_sync(turns: list[dict[str, Any]]) -> str:
    """Taşan veya biten sohbeti 2-3 cümlelik kısa Konu Kartı özetine sıkıştırır."""
    if not turns:
        return ""
    snippet = "\n".join(f"Osman: {t['user'][:180]}\nCanGPT: {t['assistant'][:200]}" for t in turns[-10:])
    prompt = (
        "<|turn>system\nVerilen sohbet kesitini Türkçe olarak en fazla 2-3 kısa cümlede, önemli olayları ve isimleri koruyarak özetle. "
        "Yalnızca özeti yaz.<turn|>\n"
        f"<|turn>user\n{snippet}<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
    )
    payload = {
        "prompt": prompt,
        "n_predict": 110,
        "temperature": 0.3,
        "stop": ["<turn|>", "<|turn>", "<eos>"],
    }
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{LLAMA_PORT}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            txt = (json.loads(resp.read().decode("utf-8")).get("content") or "").strip()
            return re.sub(r"<\|channel>thought.*?<channel\|>", "", txt, flags=re.DOTALL).strip()
    except Exception:
        return ""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global llama_proc, memory_store, voice_engine
    memory_store = HybridMemoryStore()
    voice_engine = ZeroVramVoiceEngine()
    print(f"[HAFIZA] Yüklendi: {len(memory_store.episodes)} konu kartı | {len(memory_store.turns)} ham tur", flush=True)
    print(f"[SES] Motor: {voice_engine.tts_label() if voice_engine.tts_ready() else 'TTS yok'} | STT: faster-whisper {voice_engine.whisper_model_name} (0 VRAM)", flush=True)
    llama_proc = start_llama_server()
    if voice_engine.tts_ready():
        try:
            voice_engine._ensure_anka()
        except Exception as exc:
            print(f"[TTS UYARI] Ön yükleme atlandı: {exc}", flush=True)
    try:
        yield
    finally:
        stop_llama_server()


app = FastAPI(title="CanGPT Yerel Sohbet", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    ephemeral: bool = False
    ephemeral_history: list[dict[str, str]] | None = None
    sandbox: bool = False


class DislikeRequest(BaseModel):
    session_id: str
    turn_id: str
    disliked: bool = True
    sandbox: bool = False


class ArchiveSessionRequest(BaseModel):
    session_id: str
    sandbox: bool = False


class TtsRequest(BaseModel):
    text: str


@app.get("/")
def serve_index():
    return FileResponse(STATIC_INDEX)


@app.get("/api/health")
def health():
    _, cvec_mode = resolve_active_cvec()
    return {
        "ok": llama_proc is not None and llama_proc.poll() is None,
        "model": "G4-MeroMero-26B-A4B (IQ4_XS)",
        "gpu_profile": gpu_profile_label,
        "compass_mode": cvec_mode,
        "control_vector": f"{active_cvec_path.name} (s={CVEC_SCALE:+.1f}, L{CVEC_LAYERS[0]}-{CVEC_LAYERS[1]})",
        "tts_ready": voice_engine.tts_ready() if voice_engine else False,
        "tts_engine": voice_engine.tts_label() if (voice_engine and voice_engine.tts_ready()) else "",
        "stt_model": f"faster-whisper-{voice_engine.whisper_model_name} (CPU 0 VRAM)" if voice_engine else "",
        "episodes": len(memory_store.episodes) if memory_store else 0,
        "turns": len(memory_store.turns) if memory_store else 0,
    }


@app.post("/api/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    """Tarayıcı mikrofon kaydını 0 MB VRAM ile Türkçeye çevirir."""
    assert voice_engine is not None
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Boş ses kaydı")
    try:
        text = voice_engine.transcribe_audio_bytes(raw, mime_hint=audio.content_type or "audio/webm")
        return {"text": text}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT hatası: {exc}")


@app.post("/api/tts")
def text_to_speech(req: TtsRequest):
    """CanGPT cümlesini 0 MB VRAM Piper-Arbor ONNX ile WAV sese dönüştürür."""
    assert voice_engine is not None
    if not voice_engine.tts_ready():
        raise HTTPException(status_code=503, detail="Arbor TTS ONNX modeli henüz hazır değil")
    wav_bytes = voice_engine.synthesize_wav_bytes(req.text)
    if not wav_bytes:
        return Response(status_code=204)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/api/sessions")
def list_sessions():
    assert memory_store is not None
    return {"sessions": memory_store.list_sessions()}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    assert memory_store is not None
    return memory_store.load_session(session_id)


@app.post("/api/sessions/new")
def new_session(req: ArchiveSessionRequest | None = None):
    store = get_store(bool(req and req.sandbox))
    # Önceki oturumda henüz arşivlenmemiş turlar varsa Hibrit RAG'a işle
    if req and req.session_id:
        old = store.load_session(req.session_id)
        turns = old.get("turns", [])
        arch_upto = int(old.get("archived_upto", 0))
        remaining = turns[arch_upto:]
        if remaining:
            store.archive_turns_to_rag(old["id"], remaining)
            if len(turns) >= 2:
                ep_sum = summarize_turns_sync(remaining)
                if ep_sum:
                    store.add_episode_summary(old["id"], ep_sum)
            old["archived_upto"] = len(turns)
            store.save_session(old)
    new_id = uuid.uuid4().hex[:10]
    return {"session_id": new_id}


@app.post("/api/dislike")
def toggle_dislike(req: DislikeRequest):
    store = get_store(req.sandbox)
    ok = store.mark_disliked(req.session_id, req.turn_id, req.disliked)
    if not ok:
        raise HTTPException(status_code=404, detail="Tur bulunamadı")
    return {"ok": True, "turn_id": req.turn_id, "disliked": req.disliked}


@app.post("/api/chat")
def chat_stream(req: ChatRequest):
    store = get_store(req.sandbox)
    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Boş mesaj")

    session_id = req.session_id or uuid.uuid4().hex[:10]
    if req.ephemeral:
        history = req.ephemeral_history or []
        preamble = ""
    else:
        sess = store.load_session(session_id)
        history = sess.get("turns", [])
        preamble = sess.get("preamble_summary", "")

    prompt, rag_meta = store.build_gemma4_prompt(history, msg, session_preamble_summary=preamble)

    def event_gen() -> Iterator[str]:
        payload = {
            "prompt": prompt,
            "n_predict": 512,
            "temperature": 0.85,
            "top_p": 0.9,
            "repeat_penalty": 1.08,
            "repeat_last_n": 256,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 3,
            "dry_penalty_last_n": 1024,
            "stream": True,
            "stop": ["<turn|>", "<|turn>", "<eos>"],
        }
        http_req = urllib.request.Request(
            f"http://127.0.0.1:{LLAMA_PORT}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        full_chunks: list[str] = []
        t0 = time.time()
        n_tok = 0
        try:
            with urllib.request.urlopen(http_req, timeout=180) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if not body:
                        continue
                    try:
                        chunk = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    piece = chunk.get("content") or ""
                    if piece:
                        full_chunks.append(piece)
                        n_tok += 1
                        yield f"data: {json.dumps({'type': 'token', 'text': piece}, ensure_ascii=False)}\n\n"
                    if chunk.get("stop"):
                        break
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
            return

        full_text = "".join(full_chunks).strip()
        full_text = re.sub(r"<\|channel>thought.*?<channel\|>", "", full_text, flags=re.DOTALL).strip()
        elapsed = max(time.time() - t0, 0.05)
        tps = round(n_tok / elapsed, 1)

        saved = store.append_turn_to_session(session_id, msg, full_text, ephemeral=req.ephemeral)
        # Kısa süreli pencere taştıysa sohbet başı özetini güncelle
        if not req.ephemeral and saved.get("overflow_turns"):
            ov_sum = summarize_turns_sync(saved["overflow_turns"])
            if ov_sum:
                s_obj = saved["session"]
                s_obj["preamble_summary"] = ov_sum
                store.save_session(s_obj)
                store.add_episode_summary(session_id, ov_sum)

        done_payload = {
            "type": "done",
            "session_id": session_id,
            "turn_id": saved["turn"]["turn_id"],
            "tps": tps,
            "ephemeral": req.ephemeral,
            "sandbox": req.sandbox,
            "rag_hits": len(rag_meta["episodes"]) + len(rag_meta["turns"]),
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=APP_PORT, log_level="warning")
