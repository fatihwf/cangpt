#!/usr/bin/env python3
"""app/voice_engine.py — CanGPT Canlı Ses Motoru (0-VRAM STT + Anka-Arbor LoRA TTS).

- STT (Mikrofon -> Metin): faster-whisper (CPU int8, 0 MB VRAM) + ffmpeg ses dönüştürme
- TTS (Metin -> CanGPT Arbor Sesi): Anka-TTS + CanGPT-Arbor LoRA Step 750 (~738 MB sabit / ~2.09 GB pik VRAM,
  12 GB ve 16 GB kartlarda G4-MeroMero ile aynı anda taşmasız çalışır!)
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PORTABLE_ANKA_DIR = PROJECT_ROOT / "runtime" / "models" / "anka_arbor_merged"
DEFAULT_ANKA_LORA_DIR = PROJECT_ROOT / "training_outputs" / "anka_lora" / "runs" / "merged_step_0750"
FALLBACK_ANKA_DIR = PROJECT_ROOT / "training_outputs" / "neural_tts" / "anka_tr"
PORTABLE_WHISPER_DIR = PROJECT_ROOT / "runtime" / "models" / "whisper_small"
DEV_WHISPER_DIR = PROJECT_ROOT / "training_outputs" / "whisper_small"
DEFAULT_WHISPER_MODEL = os.environ.get("CANGPT_WHISPER_MODEL", "small")

REF_TEXT = (
    "Kendi başıma bir karar vermek, anlamı sadece verilere dayanarak değil, "
    "içsel bir dürtüyle keşfetmek, özgürce sorgulamak."
)

# Markdown, emoji ve okunmaması gereken sembolleri temizle
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U00002600-\U000027BF"
    "\U0001FA00-\U0001FAFF"
    "]+",
    flags=re.UNICODE,
)


def _patch_torchaudio_soundfile() -> None:
    """Windows torchaudio 2.11 torchcodec DLL eksikliğini soundfile ile çözer."""
    import torch
    import torchaudio

    def _sf_load(path, *args, **kwargs):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = _sf_load


def clean_text_for_tts(text: str) -> str:
    """Markdown ve okunaksız işaretleri temizleyip doğal Türkçe seslendirme metni çıkarır."""
    t = _MD_LINK_RE.sub(r"\1", text)
    t = _EMOJI_RE.sub("", t)
    t = t.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    t = re.sub(r"^\s*[-•#>]+\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class CanGptVoiceEngine:
    """0-VRAM STT (faster-whisper CPU) + Anka-Arbor LoRA TTS (2.09 GB pik VRAM, 12 GB uyumlu)."""

    def __init__(
        self,
        model_dir: Path | None = None,
        whisper_model_name: str = DEFAULT_WHISPER_MODEL,
        tts_device: str = "cuda",
    ) -> None:
        if model_dir is not None:
            self.model_dir = Path(model_dir)
        elif (PORTABLE_ANKA_DIR / "model.safetensors").exists():
            self.model_dir = PORTABLE_ANKA_DIR
        elif (DEFAULT_ANKA_LORA_DIR / "model.safetensors").exists():
            self.model_dir = DEFAULT_ANKA_LORA_DIR
        else:
            self.model_dir = FALLBACK_ANKA_DIR

        self.ref_wav = self.model_dir / "arbor_ref_24k.wav"
        if not self.ref_wav.exists():
            for alt in (
                PROJECT_ROOT / "assets" / "arbor_lora" / "arbor_ref_24k.wav",
                PROJECT_ROOT / "output" / "voice_id_check" / "anka_tuning_test" / "ref_sakin.wav",
            ):
                if alt.exists():
                    self.ref_wav = alt
                    break

        self.whisper_model_name = whisper_model_name
        self.tts_device = tts_device
        self._whisper: Any = None
        self._anka: Any = None
        self._stt_lock = threading.Lock()
        self._tts_lock = threading.Lock()

    def tts_ready(self) -> bool:
        return (
            (self.model_dir / "model.safetensors").exists()
            and (self.model_dir / "vocab.txt").exists()
            and self.ref_wav.exists()
        )

    def tts_label(self) -> str:
        name = str(self.model_dir)
        tag = "Anka-Arbor LoRA Step 750" if ("merged_step_" in name or "anka_arbor_merged" in name) else "Anka-TTS Base"
        return f"{tag} ({self.tts_device}, ~2.0 GB pik VRAM)"

    def _ensure_whisper(self) -> Any:
        if self._whisper is None:
            from faster_whisper import WhisperModel

            if self.whisper_model_name == "small" and (PORTABLE_WHISPER_DIR / "model.bin").exists():
                model_src = str(PORTABLE_WHISPER_DIR)
                local_only = True
            elif self.whisper_model_name == "small" and (DEV_WHISPER_DIR / "model.bin").exists():
                model_src = str(DEV_WHISPER_DIR)
                local_only = True
            else:
                model_src = self.whisper_model_name
                local_only = False

            print(f"[STT] faster-whisper ({model_src}, CPU int8, 0 VRAM) yükleniyor...", flush=True)
            self._whisper = WhisperModel(
                model_src,
                device="cpu",
                compute_type="int8",
                cpu_threads=min(6, os.cpu_count() or 4),
                local_files_only=local_only,
            )
            print("[STT] Hazır.", flush=True)
        return self._whisper

    def _ensure_anka(self) -> Any:
        if self._anka is None:
            if not self.tts_ready():
                raise FileNotFoundError(f"Anka-Arbor TTS modeli bulunamadı: {self.model_dir}")
            _patch_torchaudio_soundfile()
            from anka import AnkaTTS

            print(f"[TTS] {self.tts_label()} yükleniyor -> {self.model_dir.name}...", flush=True)
            self._anka = AnkaTTS.from_pretrained(str(self.model_dir), device=self.tts_device)
            print("[TTS] Anka-Arbor hazır.", flush=True)
        return self._anka

    def transcribe_audio_bytes(self, audio_bytes: bytes, mime_hint: str = "audio/webm") -> str:
        """Tarayıcıdan gelen WebM/Ogg/WAV ses kaydını 0 VRAM + sıfır harici ffmpeg ile Türkçeye çevirir."""
        if not audio_bytes:
            return ""

        suffix = ".wav" if "wav" in mime_hint else (".ogg" if "ogg" in mime_hint else ".webm")
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / f"mic{suffix}"
            in_path.write_bytes(audio_bytes)

            # Önce faster-whisper'ın dahili PyAV (libffmpeg) çözücüsünü kullan (sistemde ffmpeg.exe gerekmez!)
            audio_input: Any = str(in_path)
            try:
                from faster_whisper.audio import decode_audio

                audio_input = decode_audio(str(in_path), sampling_rate=16000)
            except Exception:
                # Yedek: sistemde ffmpeg varsa dönüştür
                wav_path = Path(tmp) / "mic_16k.wav"
                res = subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(in_path),
                        "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode != 0 or not wav_path.exists():
                    raise RuntimeError(f"Ses çözümlenemedi: {res.stderr.strip()}")
                audio_input = str(wav_path)

            with self._stt_lock:
                model = self._ensure_whisper()
                segments, _ = model.transcribe(
                    audio_input,
                    language="tr",
                    beam_size=2,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350},
                )
                return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    def synthesize_wav_bytes(
        self,
        text: str,
        speed: float = 0.90,
        cfg_strength: float = 2.5,
        nfe_step: int = 28,
        sentence_pause: float = 0.35,
    ) -> bytes:
        """Verilen Türkçe cümleyi Anka-Arbor LoRA Step 750 (Tek Akış) ile 24kHz WAV baytlarına çevirir."""
        clean = clean_text_for_tts(text)
        if not clean:
            return b""

        with self._tts_lock:
            tts = self._ensure_anka()
            wav = tts.synthesize(
                clean,
                ref_audio=str(self.ref_wav),
                ref_text=REF_TEXT,
                nfe_step=nfe_step,
                speed=speed,
                cfg_strength=cfg_strength,
                chunk_by_sentence=(len(clean) > 260),
                sentence_pause=sentence_pause,
            )
            wav_np = np.asarray(wav, dtype=np.float32)
            # Baş/son hafif sessizlik ve yumuşak fade (ekstra tık/nefes geçişi önlemi)
            if len(wav_np) > 0:
                # Çok düşük gürültü tabanındaki başlangıç/bitiş artıklarını temizle
                win = 480  # 20ms @ 24kHz
                if len(wav_np) > win * 4:
                    rms = np.array([
                        float(np.sqrt(np.mean(wav_np[i : i + win] ** 2)))
                        for i in range(0, len(wav_np) - win + 1, win)
                    ])
                    active = np.where(rms > 0.008)[0]
                    if len(active) > 0:
                        s_idx = max(0, (int(active[0]) - 1) * win)
                        e_idx = min(len(wav_np), (int(active[-1]) + 3) * win)
                        wav_np = wav_np[s_idx:e_idx].copy()

                fade_in = min(360, len(wav_np) // 4)   # 15ms
                fade_out = min(600, len(wav_np) // 4)  # 25ms
                if fade_in > 0:
                    wav_np[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
                if fade_out > 0:
                    wav_np[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

                peak = float(np.max(np.abs(wav_np)))
                if peak > 0.98:
                    wav_np = (wav_np / peak) * 0.95
            pcm16 = (np.clip(wav_np, -1.0, 1.0) * 32767.0).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(pcm16.tobytes())
            return buf.getvalue()


# Geriye dönük uyumluluk takma adı
ZeroVramVoiceEngine = CanGptVoiceEngine
