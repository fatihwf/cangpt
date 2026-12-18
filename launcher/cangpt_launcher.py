#!/usr/bin/env python3
"""launcher/cangpt_launcher.py — CanGPT Tek Tık Masaüstü Başlatıcı & İlk Açılış Kurulum Sihirbazı.

Saf Python standart kütüphanesi ile yazılmıştır (PyInstaller ile ~9 MB CanGPT.exe olarak derlenir).
İlk açılışta siyah arka plan + ortada büyük beyaz ilerleme çubuğu ile:
  1) Taşınabilir Python 3.11 + PyTorch CUDA (cu128) + gerekli paketler (uv ile, sisteme bulaşmaz)
  2) llama.cpp CUDA b13435 + cudart ekran kartı motoru
  3) G4-MeroMero-26B-A4B (IQ4_XS, 12.96 GB) ana beyin
  4) Resmi Anka-TTS + Vocos 24kHz + CanGPT Arbor LoRA Step 500 otomatik birleştirme
  5) faster-whisper-small (464 MB) çevrimdışı mikrofon dinleyici
  6) multilingual-e5-small (470 MB) uzun süreli hibrit hafıza motoru
bileşenlerini kesintide kaldığı yerden devam edecek şekilde (curl.exe -C -) indirip kurar ve
doğrudan karanlık yağmurlu hikaye ekranı + sesli sohbeti açar.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import zipfile
from pathlib import Path
from typing import Any

# === SABİT & DOĞRULANMIŞ İNDİRME KAYNAKLARI ===
UV_ZIP_URL = "https://github.com/astral-sh/uv/releases/download/0.13.17/uv-x86_64-pc-windows-msvc.zip"
LLAMA_TAG = "b13435"
LLAMA_ZIP_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip"
CUDART_ZIP_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip"

MERO_FILENAME = "G4-MeroMero-26B-A4B.i1-IQ4_XS.gguf"
MERO_GGUF_URL = f"https://huggingface.co/mradermacher/G4-MeroMero-26B-A4B-i1-GGUF/resolve/main/{MERO_FILENAME}"
MERO_EXPECTED_BYTES = 13_917_000_000

ANKA_FILES = [
    ("model.safetensors", "https://huggingface.co/krmkayabasi/Anka-TTS/resolve/main/model.safetensors", 1_350_000_000),
    ("vocab.txt", "https://huggingface.co/krmkayabasi/Anka-TTS/resolve/main/vocab.txt", 10_000),
]

VOCOS_FILES = [
    ("config.yaml", "https://huggingface.co/charactr/vocos-mel-24khz/resolve/main/config.yaml", 2_000),
    ("pytorch_model.bin", "https://huggingface.co/charactr/vocos-mel-24khz/resolve/main/pytorch_model.bin", 54_000_000),
]

WHISPER_FILES = [
    ("config.json", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/config.json", 3_000),
    ("tokenizer.json", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/tokenizer.json", 2_500_000),
    ("vocabulary.txt", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/vocabulary.txt", 470_000),
    ("model.bin", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin", 484_000_000),
]

E5_FILES = [
    ("config.json", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/config.json", 1_000),
    ("modules.json", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/modules.json", 500),
    ("sentence_bert_config.json", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/sentence_bert_config.json", 200),
    ("sentencepiece.bpe.model", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/sentencepiece.bpe.model", 5_100_000),
    ("special_tokens_map.json", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/special_tokens_map.json", 500),
    ("tokenizer.json", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/tokenizer.json", 17_100_000),
    ("tokenizer_config.json", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/tokenizer_config.json", 500),
    ("1_Pooling/config.json", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/1_Pooling/config.json", 300),
    ("model.safetensors", "https://huggingface.co/intfloat/multilingual-e5-small/resolve/main/model.safetensors", 471_000_000),
]

CORE_PIP_PKGS = [
    "fastapi",
    "uvicorn",
    "python-multipart",
    "numpy",
    "soundfile",
    "safetensors",
    "sentence-transformers",
    "faster-whisper",
    "vocos",
    "einops",
    "x-transformers",
    "ema-pytorch",
    "librosa",
    "cached-path",
    "jieba",
    "pypinyin",
    "omegaconf",
    "transformers",
    "accelerate",
    "hydra-core",
    "tomli",
    "tqdm",
    "pydantic",
]

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def resolve_app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def find_free_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    return preferred


def format_bytes(n: float) -> str:
    if n >= 1024 ** 3:
        return f"{n / (1024 ** 3):.2f} GB"
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{int(n)} B"


def detect_gpu_info() -> tuple[str, int, str]:
    """(gpu_label, vram_mib, warning_msg)"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        name = parts[0].replace("NVIDIA GeForce ", "")
        mib = int(parts[1])
        gb = mib / 1024.0
        warn = ""
        if mib < 7500:
            warn = f"Ekran kartın {gb:.1f} GB VRAM'e sahip. CanGPT en rahat 8 GB ve üzeri NVIDIA kartlarda çalışır; yine de kurmayı deneyebilirsin."
        return f"{name} ({gb:.0f} GB)", mib, warn
    except Exception:
        return "NVIDIA GPU bulunamadı", 0, (
            "Sistemde NVIDIA ekran kartı (nvidia-smi) algılanamadı. "
            "CanGPT NVIDIA CUDA destekli kartlar için tasarlandı; kurulum devam edebilir ancak yanıtlar yavaş olabilir."
        )


class LauncherState:
    def __init__(self, app_root: Path, dev_python: Path | None = None) -> None:
        self.app_root = app_root
        self.runtime_dir = app_root / "runtime"
        self.models_dir = self.runtime_dir / "models"
        self.llama_dir = self.runtime_dir / "llama_cuda"
        self.venv_dir = self.runtime_dir / "venv"
        self.uv_dir = self.runtime_dir / "uv"
        self.py_dir = self.runtime_dir / "python"
        self.hf_cache_dir = self.runtime_dir / "hf_cache"
        self.lora_assets_dir = app_root / "assets" / "arbor_lora"
        self.install_marker = self.runtime_dir / ".installed_v1"
        self.dev_python = dev_python

        self.app_port = find_free_port(8000)
        self.server_proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.worker_started = False

        gpu_label, gpu_mib, gpu_warn = detect_gpu_info()
        disk_free_gb = shutil.disk_usage(str(app_root)).free / (1024 ** 3)
        disk_warn = ""
        can_install = True
        if not self.is_installed() and disk_free_gb < 22.0:
            disk_warn = (
                f"Diskte şu an {disk_free_gb:.1f} GB boş yer var. "
                "Kurulum için en az 22 GB boş alan gerekiyor; lütfen biraz yer açıp tekrar dene."
            )
            can_install = False

        self.data: dict[str, Any] = {
            "phase": "booting" if self.is_installed() else "needs_install",
            "gpu_label": gpu_label,
            "gpu_mib": gpu_mib,
            "disk_free_gb": disk_free_gb,
            "warning": disk_warn or gpu_warn,
            "can_install": can_install,
            "stage_title": "CanGPT Uyanıyor..." if self.is_installed() else "Kurulum Bekleniyor",
            "stage_desc": "Ekran kartına beyin ve Arbor ses motoru yükleniyor..." if self.is_installed() else "",
            "overall_pct": 0.0,
            "indeterminate": self.is_installed(),
            "detail": "",
            "error": "",
            "app_url": "",
            "steps": self._initial_steps(),
        }

    def _initial_steps(self) -> list[dict[str, str]]:
        return [
            {"id": "python", "label": "Taşınabilir Python & PyTorch CUDA Ortamı", "size": "~2.8 GB", "state": "pending"},
            {"id": "llama", "label": "Ekran Kartı Motoru (llama.cpp CUDA)", "size": "745 MB", "state": "pending"},
            {"id": "brain", "label": "CanGPT Ana Beyni (G4-MeroMero 26B)", "size": "12.96 GB", "state": "pending"},
            {"id": "voice", "label": "CanGPT Arbor Sesi (Anka-TTS + LoRA Birleşimi)", "size": "1.35 GB", "state": "pending"},
            {"id": "whisper", "label": "Çevrimdışı Mikrofon Kulağı (Whisper Small)", "size": "464 MB", "state": "pending"},
            {"id": "memory", "label": "Uzun Süreli Hibrit Hafıza (E5 Small)", "size": "470 MB", "state": "pending"},
        ]

    def is_installed(self) -> bool:
        if self.dev_python and self.dev_python.exists():
            return True
        return (
            self.install_marker.exists()
            and (self.venv_dir / "Scripts" / "python.exe").exists()
            and (self.llama_dir / "llama-server.exe").exists()
            and (self.models_dir / MERO_FILENAME).exists()
            and (self.models_dir / "anka_arbor_merged" / "model.safetensors").exists()
            and (self.models_dir / "whisper_small" / "model.bin").exists()
            and (self.models_dir / "e5_small" / "model.safetensors").exists()
        )

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.data))

    def update(self, **kwargs: Any) -> None:
        with self.lock:
            self.data.update(kwargs)

    def set_step_state(self, step_id: str, state: str) -> None:
        with self.lock:
            for s in self.data["steps"]:
                if s["id"] == step_id:
                    s["state"] = state
                    break

    def _download_file(
        self,
        url: str,
        dest: Path,
        expected_bytes: int,
        pct_start: float,
        pct_end: float,
        title: str,
        desc: str,
    ) -> None:
        """curl.exe -C - ile Windows Schannel TLS üzerinden kesintide devam edebilen canlı indirme."""
        if dest.exists() and dest.stat().st_size >= max(1, int(expected_bytes * 0.90)):
            self.update(overall_pct=pct_end)
            return

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")

        cmd = [
            "curl.exe",
            "-fL",
            "-C", "-",
            "--retry", "8",
            "--retry-all-errors",
            "--retry-delay", "3",
            "--connect-timeout", "20",
            "-sS",
            "-o", str(part),
            url,
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )

        last_t = time.time()
        last_sz = part.stat().st_size if part.exists() else 0
        smooth_bps = 0.0

        while proc.poll() is None:
            now = time.time()
            cur_sz = part.stat().st_size if part.exists() else 0
            dt = max(now - last_t, 0.05)
            if dt >= 0.4:
                inst_bps = max(0.0, (cur_sz - last_sz) / dt)
                smooth_bps = inst_bps if smooth_bps == 0 else (0.7 * smooth_bps + 0.3 * inst_bps)
                last_t = now
                last_sz = cur_sz

            frac = min(0.995, cur_sz / max(expected_bytes, 1))
            overall = pct_start + frac * (pct_end - pct_start)
            speed_txt = f" · {smooth_bps / (1024 * 1024):.1f} MB/s" if smooth_bps > 10_000 else ""
            detail = f"{format_bytes(cur_sz)} / {format_bytes(expected_bytes)}{speed_txt}"
            self.update(
                stage_title=title,
                stage_desc=desc,
                overall_pct=overall,
                indeterminate=False,
                detail=detail,
            )
            time.sleep(0.25)

        if proc.returncode != 0:
            err = (proc.stderr.read() if proc.stderr else "").strip()
            raise RuntimeError(f"İndirme başarısız ({dest.name}): {err or f'curl kod={proc.returncode}'}")

        if not part.exists() or part.stat().st_size == 0:
            raise RuntimeError(f"İndirilen dosya boş görünüyor: {dest.name}")

        part.replace(dest)
        self.update(overall_pct=pct_end)

    def _run_cmd_logged(self, cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
        run_env = (env if env is not None else os.environ).copy()
        run_env["PYTHONUTF8"] = "1"
        run_env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd or self.app_root),
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        tail: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.strip()
            if s:
                tail.append(s)
                if len(tail) > 20:
                    tail.pop(0)
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError("Komut başarısız oldu:\n" + "\n".join(tail[-6:]))

    def start_install_or_boot(self) -> None:
        with self.lock:
            if self.worker_started:
                return
            self.worker_started = True
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self) -> None:
        try:
            if not self.is_installed():
                self._run_full_install()
            self._boot_cangpt_server()
        except Exception as e:
            self.update(
                error=str(e),
                indeterminate=False,
            )
            with self.lock:
                self.worker_started = False

    def _run_full_install(self) -> None:
        self.update(phase="installing", error="", indeterminate=False, overall_pct=0.0)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        dl_tmp = self.runtime_dir / "_downloads"
        dl_tmp.mkdir(parents=True, exist_ok=True)

        # === ADIM 1 (0% -> 18%): Taşınabilir Python 3.11 + PyTorch CUDA (uv ile) ===
        self.set_step_state("python", "active")
        uv_exe = self.uv_dir / "uv.exe"
        if not uv_exe.exists():
            uv_zip = dl_tmp / "uv.zip"
            self._download_file(
                UV_ZIP_URL, uv_zip, 16_500_000, 0.0, 2.0,
                "Çalışma Ortamı İndiriliyor",
                "Sisteme hiçbir şey bulaştırmayan taşınabilir paket yöneticisi indiriliyor...",
            )
            self.uv_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(uv_zip, "r") as zf:
                zf.extractall(self.uv_dir)
            # uv.exe alt klasördeyse köke taşı
            if not uv_exe.exists():
                for found in self.uv_dir.rglob("uv.exe"):
                    shutil.copy2(found, uv_exe)
                    break
            try:
                uv_zip.unlink()
            except OSError:
                pass

        uv_env = os.environ.copy()
        uv_env["UV_PYTHON_INSTALL_DIR"] = str(self.py_dir)
        uv_env["UV_CACHE_DIR"] = str(self.runtime_dir / "_uv_cache")
        uv_env["UV_HTTP_TIMEOUT"] = "180"

        venv_python = self.venv_dir / "Scripts" / "python.exe"
        if not venv_python.exists():
            self.update(
                stage_title="Taşınabilir Python 3.11 Kuruluyor",
                stage_desc="CanGPT'ye özel izole Python çalışma ortamı hazırlanıyor (sistemine dokunmaz)...",
                overall_pct=3.5,
                indeterminate=True,
                detail="Python 3.11 kuruluyor...",
            )
            self._run_cmd_logged([str(uv_exe), "python", "install", "3.11"], env=uv_env)
            self._run_cmd_logged([str(uv_exe), "venv", str(self.venv_dir), "--python", "3.11", "--seed"], env=uv_env)

        py_ready_marker = self.venv_dir / ".pkgs_ready_v1"
        if not py_ready_marker.exists():
            self.update(
                stage_title="PyTorch CUDA & Yapay Zeka Paketleri İndiriliyor",
                stage_desc="Ses sentezi, mikrofon dinleme ve yerel hafıza motorunun çalışması için PyTorch CUDA (RTX 20/30/40/50 uyumlu) kuruluyor...",
                overall_pct=6.0,
                indeterminate=True,
                detail="~2.8 GB paket indiriliyor ve kuruluyor (birkaç dakika sürebilir)...",
            )
            self._run_cmd_logged(
                [
                    str(uv_exe), "pip", "install",
                    "--python", str(venv_python),
                    "--index-url", "https://download.pytorch.org/whl/cu128",
                    "torch==2.9.1", "torchaudio==2.9.1",
                ],
                env=uv_env,
            )
            self.update(
                stage_title="Ses & Hafıza Kütüphaneleri Kuruluyor",
                stage_desc="CanGPT sunucusu, Arbor ses motoru ve çevrimdışı mikrofon kütüphaneleri ekleniyor...",
                overall_pct=14.0,
                indeterminate=True,
                detail="Hafıza ve ses paketleri kuruluyor...",
            )
            self._run_cmd_logged(
                [str(uv_exe), "pip", "install", "--python", str(venv_python), *CORE_PIP_PKGS],
                env=uv_env,
            )
            # f5-tts ve anka-tts'i --no-deps ile kur ki PyTorch cu128 asla bozulmasın!
            self._run_cmd_logged(
                [str(uv_exe), "pip", "install", "--python", str(venv_python), "--no-deps", "f5-tts", "anka-tts"],
                env=uv_env,
            )
            py_ready_marker.write_text("ok", encoding="utf-8")
            # Diski şişirmemek için uv önbelleğini temizle
            shutil.rmtree(self.runtime_dir / "_uv_cache", ignore_errors=True)

        self.set_step_state("python", "done")
        self.update(overall_pct=18.0, indeterminate=False)

        # === ADIM 2 (18% -> 24%): llama.cpp CUDA b13435 + cudart ===
        self.set_step_state("llama", "active")
        if not (self.llama_dir / "llama-server.exe").exists():
            llama_zip = dl_tmp / f"llama-{LLAMA_TAG}-cuda124.zip"
            cudart_zip = dl_tmp / f"cudart-{LLAMA_TAG}-cuda124.zip"
            self._download_file(
                LLAMA_ZIP_URL, llama_zip, 390_000_000, 18.0, 20.8,
                "Ekran Kartı Motoru İndiriliyor (llama.cpp CUDA)",
                "CanGPT'nin beynini ekran kartında yüksek hızda çalıştıran yerel motor indiriliyor...",
            )
            self._download_file(
                CUDART_ZIP_URL, cudart_zip, 391_000_000, 20.8, 23.4,
                "CUDA Kütüphaneleri İndiriliyor",
                "NVIDIA ekran kartı için gerekli CUDA çalışma dosyaları indiriliyor (ekstra CUDA kurmana gerek kalmaz)...",
            )
            self.update(
                stage_title="Ekran Kartı Motoru Açılıyor",
                stage_desc="İndirilen motor dosyaları yerleştiriliyor...",
                overall_pct=23.6,
                indeterminate=True,
                detail="Arşiv açılıyor...",
            )
            self.llama_dir.mkdir(parents=True, exist_ok=True)
            for zpath in (llama_zip, cudart_zip):
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(self.llama_dir)
                try:
                    zpath.unlink()
                except OSError:
                    pass
            # Eğer zip içinden alt klasör çıktıysa llama-server.exe'nin olduğu yeri düzle
            if not (self.llama_dir / "llama-server.exe").exists():
                for found in self.llama_dir.rglob("llama-server.exe"):
                    src_dir = found.parent
                    for item in src_dir.iterdir():
                        shutil.move(str(item), str(self.llama_dir / item.name))
                    break
        self.set_step_state("llama", "done")
        self.update(overall_pct=24.0, indeterminate=False)

        # === ADIM 3 (24% -> 84%): CanGPT Ana Beyni (G4-MeroMero-26B-A4B IQ4_XS — 12.96 GB) ===
        self.set_step_state("brain", "active")
        self._download_file(
            MERO_GGUF_URL,
            self.models_dir / MERO_FILENAME,
            MERO_EXPECTED_BYTES,
            24.0,
            84.0,
            "CanGPT Ana Beyni İndiriliyor (G4-MeroMero 26B)",
            "CanGPT'nin kişiliği, mizahı, düşünme gücü ve sohbet yeteneğini taşıyan ana yapay zeka modeli indiriliyor. En büyük dosya budur (~12.96 GB); kesilirse kaldığı yerden devam eder.",
        )
        self.set_step_state("brain", "done")

        # === ADIM 4 (84% -> 93%): Anka-TTS Base + Vocos 24kHz + Arbor LoRA Step 500 Birleştirme ===
        self.set_step_state("voice", "active")
        merged_dir = self.models_dir / "anka_arbor_merged"
        if not (merged_dir / "model.safetensors").exists():
            anka_base_dir = dl_tmp / "anka_base"
            for fname, url, exp in ANKA_FILES:
                p_start = 84.0 if fname == "model.safetensors" else 90.2
                p_end = 90.2 if fname == "model.safetensors" else 90.5
                self._download_file(
                    url, anka_base_dir / fname, exp, p_start, p_end,
                    "CanGPT'nin Ses Tabanı İndiriliyor (Anka-TTS)",
                    "Doğal Türkçe vurgu ve nefes modeli indiriliyor; ardından bizim özel Arbor ses adaptörümüzle birleştirilecek...",
                )
            self.update(
                stage_title="CanGPT Arbor Sesi Birleştiriliyor",
                stage_desc="Resmi Anka-TTS tabanı ile CanGPT'ye özel eğitilmiş Arbor LoRA Step 500 ağırlıkları birleştiriliyor...",
                overall_pct=91.0,
                indeterminate=True,
                detail="Ses katmanları birleştiriliyor (~5 sn)...",
            )
            self._run_cmd_logged(
                [
                    str(venv_python),
                    str(self.app_root / "app" / "merge_arbor_lora.py"),
                    "--base-dir", str(anka_base_dir),
                    "--lora-dir", str(self.lora_assets_dir),
                    "--out-dir", str(merged_dir),
                ]
            )
            shutil.rmtree(anka_base_dir, ignore_errors=True)

        # Vocos 24kHz vocoder'ı yerel HF önbelleğine yerleştir (kurulum sonrası %100 çevrimdışı!)
        vocos_snap = self.hf_cache_dir / "hub" / "models--charactr--vocos-mel-24khz" / "snapshots" / "main"
        vocos_refs = self.hf_cache_dir / "hub" / "models--charactr--vocos-mel-24khz" / "refs"
        if not (vocos_snap / "pytorch_model.bin").exists():
            for fname, url, exp in VOCOS_FILES:
                self._download_file(
                    url, vocos_snap / fname, exp, 91.5, 93.0,
                    "Ses Çıkış Motoru İndiriliyor (Vocos 24kHz)",
                    "CanGPT'nin sesini berrak 24 kHz dalga formuna çeviren vocoder indiriliyor...",
                )
            vocos_refs.mkdir(parents=True, exist_ok=True)
            (vocos_refs / "main").write_text("main", encoding="utf-8")

        self.set_step_state("voice", "done")
        self.update(overall_pct=93.0, indeterminate=False)

        # === ADIM 5 (93% -> 96.5%): Çevrimdışı Mikrofon Kulağı (faster-whisper-small) ===
        self.set_step_state("whisper", "active")
        whisper_dir = self.models_dir / "whisper_small"
        if not (whisper_dir / "model.bin").exists():
            total_w = sum(x[2] for x in WHISPER_FILES)
            acc = 0
            for fname, url, exp in WHISPER_FILES:
                p0 = 93.0 + 3.5 * (acc / total_w)
                acc += exp
                p1 = 93.0 + 3.5 * (acc / total_w)
                self._download_file(
                    url, whisper_dir / fname, exp, p0, p1,
                    "Mikrofon Dinleyici İndiriliyor (Whisper Small)",
                    "Mikrofonla konuştuğunda sesini tamamen çevrimdışı ve ekran kartı kullanmadan yazıya çeviren model indiriliyor...",
                )
        self.set_step_state("whisper", "done")

        # === ADIM 6 (96.5% -> 100%): Uzun Süreli Hibrit Hafıza (multilingual-e5-small) ===
        self.set_step_state("memory", "active")
        e5_dir = self.models_dir / "e5_small"
        if not (e5_dir / "model.safetensors").exists():
            total_e = sum(x[2] for x in E5_FILES)
            acc = 0
            for fname, url, exp in E5_FILES:
                p0 = 96.5 + 3.5 * (acc / total_e)
                acc += exp
                p1 = 96.5 + 3.5 * (acc / total_e)
                self._download_file(
                    url, e5_dir / fname, exp, p0, p1,
                    "Uzun Süreli Hafıza İndiriliyor (E5 Small)",
                    "Eski sohbetleri ve CanGPT'nin tüm anılarını hatırlamasını sağlayan hibrit hafıza motoru indiriliyor...",
                )
        self.set_step_state("memory", "done")

        shutil.rmtree(dl_tmp, ignore_errors=True)
        self.install_marker.write_text("v1\n", encoding="utf-8")
        self.update(overall_pct=100.0, detail="Kurulum tamamlandı!")

    def _boot_cangpt_server(self) -> None:
        self.update(
            phase="booting",
            stage_title="CanGPT Uyanıyor...",
            stage_desc="Ana beyin ve Arbor ses motoru ekran kartına yükleniyor. Birkaç saniye içinde kara delikten dönüş hikayesi açılacak...",
            indeterminate=True,
            detail="Sunucu başlatılıyor...",
            steps=[],
            error="",
        )

        py_exe = self.dev_python if (self.dev_python and self.dev_python.exists()) else (self.venv_dir / "Scripts" / "python.exe")
        if not py_exe.exists():
            raise FileNotFoundError(f"Python çalıştırıcısı bulunamadı: {py_exe}")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_VERBOSITY"] = "error"
        env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        env["CANGPT_PORT"] = str(self.app_port)
        env["CANGPT_LLAMA_PORT"] = str(find_free_port(18089))
        if self.hf_cache_dir.exists():
            env["HF_HOME"] = str(self.hf_cache_dir)
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"

        log_path = self.runtime_dir / "cangpt_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(log_path, "w", encoding="utf-8", errors="replace")

        self.server_proc = subprocess.Popen(
            [str(py_exe), str(self.app_root / "app" / "cangpt_server.py")],
            cwd=str(self.app_root),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW,
        )

        health_url = f"http://127.0.0.1:{self.app_port}/api/health"
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.server_proc.poll() is not None:
                log_f.close()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"CanGPT sunucusu başlatılamadı:\n{tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=2) as r:
                    h = json.loads(r.read().decode("utf-8"))
                    if h.get("ok"):
                        self.update(
                            phase="ready",
                            indeterminate=False,
                            overall_pct=100.0,
                            app_url=f"http://127.0.0.1:{self.app_port}/",
                            detail="Hazır",
                        )
                        return
            except Exception:
                elapsed = int(time.time() - t0)
                self.update(detail=f"Model ve ses motoru yükleniyor ({elapsed}s)...")
            time.sleep(0.8)

        raise TimeoutError("CanGPT sunucusu 180 saniye içinde yanıt vermedi.")

    def shutdown(self) -> None:
        proc = self.server_proc
        if proc and proc.poll() is None:
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=CREATE_NO_WINDOW,
                        timeout=8,
                    )
                else:
                    proc.terminate()
            except Exception:
                pass


def make_handler(state: LauncherState):
    setup_html_path = state.app_root / "app" / "static" / "setup.html"

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = setup_html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/status"):
                self._send_json(state.snapshot())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/api/start":
                state.start_install_or_boot()
                self._send_json({"ok": True})
            else:
                self.send_error(404)

    return Handler


def find_chromium_app_browser() -> Path | None:
    candidates = [
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="CanGPT Masaüstü Başlatıcı")
    ap.add_argument("--dev-python", type=Path, default=None, help="Geliştirme testi için mevcut Python yolu")
    ap.add_argument("--no-browser", action="store_true", help="Pencere açmadan yalnızca yerel portta test et")
    args = ap.parse_args()

    app_root = resolve_app_root()
    state = LauncherState(app_root, dev_python=args.dev_python)
    ui_port = find_free_port(18080)
    ui_url = f"http://127.0.0.1:{ui_port}/"

    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", ui_port), make_handler(state))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # Kuruluysa hiç bekletmeden doğrudan CanGPT'yi uyandırmaya başla
    if state.is_installed():
        state.start_install_or_boot()

    browser_proc: subprocess.Popen | None = None
    try:
        if args.no_browser:
            print(f"[LAUNCHER] UI hazır -> {ui_url}", flush=True)
            while True:
                time.sleep(1)
        else:
            browser_exe = find_chromium_app_browser()
            if browser_exe:
                profile_dir = app_root / "runtime" / "ui_profile"
                # Yeni profilde Edge eklentilerinin (ör. AdBlock karşılama sekmesi) açılmasını önle
                for ext_dir in (
                    profile_dir / "Default" / "Extensions",
                    profile_dir / "Default" / "Extension State",
                ):
                    if ext_dir.exists():
                        shutil.rmtree(ext_dir, ignore_errors=True)
                profile_dir.mkdir(parents=True, exist_ok=True)
                t_open = time.time()
                browser_proc = subprocess.Popen(
                    [
                        str(browser_exe),
                        f"--app={ui_url}",
                        "--window-size=1180,840",
                        f"--user-data-dir={profile_dir}",
                        "--autoplay-policy=no-user-gesture-required",
                        "--disable-extensions",
                        "--disable-component-extensions-with-background-pages",
                        "--disable-default-apps",
                        "--disable-sync",
                        "--disable-features=msEdgeStartupBoost",
                        "--no-first-run",
                        "--no-default-browser-check",
                    ],
                )
                browser_proc.wait()
                # Eğer Edge başka bir çocuk sürece devredip hemen (<4sn) döndüyse sunucu kapanana dek bekle
                if time.time() - t_open < 4.0:
                    while True:
                        if state.server_proc is not None and state.server_proc.poll() is not None:
                            break
                        time.sleep(1.5)
            else:
                webbrowser.open(ui_url)
                while True:
                    time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        state.shutdown()
        try:
            httpd.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
