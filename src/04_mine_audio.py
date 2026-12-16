#!/usr/bin/env python3
"""04_mine_audio.py — Çekirdek ses madenciliği ve konuşmacı ayrıştırma hattı.

VRAM Hijyeni (16 GB tek GPU):
    Aşama 1: pyannote/wespeaker-voxceleb-resnet34-LM ile anchor embedding -> VRAM temizliği
    Aşama 2: WhisperX large-v3-turbo (TR) -> VRAM temizliği -> Türkçe wav2vec2 hizalama -> VRAM temizliği
    Aşama 3: pyannote/speaker-diarization-3.1 -> VRAM temizliği
    Aşama 4: WeSpeaker ile segment voiceprint eşleştirme -> VRAM temizliği
    Aşama 5: Kelime atama, backchannel birleştirme ve JSONL çıktıları (CPU)

Kullanım:
    python src/04_mine_audio.py --input vocals_16k/25a5sOCzMz0_pilot.wav
    python src/04_mine_audio.py --input vocals_16k/25a5sOCzMz0_pilot.wav --tau-can 0.60 --tau-str 0.45
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv
from scipy.signal import resample_poly
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANCHORS_DIR = PROJECT_ROOT / "anchors"
OUTPUT_DIR = PROJECT_ROOT / "output"
VIDEOS_CONFIG_PATH = PROJECT_ROOT / "videos.json"

TARGET_SR = 16000
WESPEAKER_REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
DIARIZATION_REPO = "pyannote/speaker-diarization-3.1"
WHISPER_MODEL_NAME = "large-v3-turbo"
REQUIRED_ANCHORS = ("cangpt", "streamer_calm", "streamer_loud")


def release_vram(*objects: Any) -> None:
    """Referansları bırakır ve CUDA VRAM önbelleğini zorla temizler."""
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def get_hf_token() -> str:
    """HF_TOKEN değerini .env veya ortam değişkenlerinden güvenli şekilde okur."""
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token or token == "hf_your_token_here":
        raise RuntimeError(
            "HF_TOKEN bulunamadı veya şablon değerde bırakılmış.\n"
            "Lütfen proje köküne `.env` dosyası oluşturup `HF_TOKEN=hf_...` ekleyin "
            "ve Hugging Face üzerinde şu modellerin lisanslarını onaylayın:\n"
            f"  - {DIARIZATION_REPO}\n"
            f"  - pyannote/segmentation-3.0\n"
            f"  - pyannote/speaker-diarization-community-1\n"
            f"  - {WESPEAKER_REPO}"
        )
    return token


def load_audio_16k_mono(wav_path: Path) -> np.ndarray:
    """WAV dosyasını 16 kHz mono float32 numpy dizisi olarak okur."""
    if not wav_path.exists():
        raise FileNotFoundError(f"Ses dosyası bulunamadı: {wav_path}")

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        gcd = int(np.gcd(sr, TARGET_SR))
        audio = resample_poly(audio, TARGET_SR // gcd, sr // gcd).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Embedding vektörünü L2-normalize eder."""
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm < 1e-12:
        return flat
    return flat / norm


def _from_pretrained_with_token(loader_fn: Any, repo_id: str, hf_token: str) -> Any:
    """pyannote.audio 4.x (`token=`) ve 3.x (`use_auth_token=`) imzalarıyla uyumlu, ağ kesintisine dayanıklı yükleyici."""
    import time

    sig = inspect.signature(loader_fn)
    kw = {"token": hf_token} if "token" in sig.parameters else {"use_auth_token": hf_token}
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            return loader_fn(repo_id, **kw)
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                print(f"  [UYARI] {repo_id} yüklenirken geçici hata (deneme {attempt}/3): {exc}")
                time.sleep(2.0 * attempt)
    # Son çare: yerel HF önbelleğinden çevrimdışı yüklemeyi dene
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        return loader_fn(repo_id, **kw)
    except Exception:
        raise last_exc  # type: ignore[misc]
    finally:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline


def load_wespeaker_inference(hf_token: str, device: str) -> tuple[Any, Any]:
    """WeSpeaker modelini ve whole-window Inference sarmalayıcısını yükler."""
    from pyannote.audio import Inference, Model

    model = _from_pretrained_with_token(Model.from_pretrained, WESPEAKER_REPO, hf_token)
    if model is None:
        raise RuntimeError(
            f"{WESPEAKER_REPO} yüklenemedi. HF_TOKEN geçerliliğini ve lisans onayını kontrol edin."
        )
    inference = Inference(model, window="whole", device=torch.device(device))
    return model, inference


def embed_waveform(inference: Any, audio_16k: np.ndarray) -> np.ndarray:
    """Bellekteki 16 kHz mono float32 ses parçasından L2-normalize embedding çıkarır."""
    waveform = torch.from_numpy(audio_16k).unsqueeze(0)  # (1, samples)
    emb = inference({"waveform": waveform, "sample_rate": TARGET_SR})
    if hasattr(emb, "data"):
        emb = emb.data
    if isinstance(emb, torch.Tensor):
        emb = emb.detach().cpu().numpy()
    return l2_normalize(emb)


def extract_anchor_embeddings(
    anchors_dir: Path, hf_token: str, device: str
) -> dict[str, list[np.ndarray]]:
    """anchors/ altındaki referans dosyaların L2-normalize embedding vektörlerini çıkarır.

    Gerekli dosyalar: cangpt.wav, streamer_calm.wav, streamer_loud.wav.
    Varsa ek cangpt_*.wav (örn. cangpt_phone.wav) ve streamer_*.wav dosyaları da otomatik eklenir.
    """
    missing = [
        anchors_dir / f"{name}.wav"
        for name in REQUIRED_ANCHORS
        if not (anchors_dir / f"{name}.wav").exists()
    ]
    if missing:
        missing_str = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Eksik anchor ses dosyaları var:\n  - {missing_str}\n"
            "Önce src/03_slice_anchor.py ile 3 referans dosyayı oluşturun."
        )

    can_files = sorted(anchors_dir.glob("cangpt*.wav"))
    str_files = sorted(anchors_dir.glob("streamer*.wav"))
    all_files = can_files + str_files

    print(
        f"[Aşama 1/4] Anchor embedding'leri çıkarılıyor (WeSpeaker: "
        f"{len(can_files)} CanGPT, {len(str_files)} Yayıncı)..."
    )
    model, inference = load_wespeaker_inference(hf_token, device)
    by_name: dict[str, np.ndarray] = {}
    try:
        for wav_path in tqdm(all_files, desc="Anchor Embedding", unit="dosya"):
            wav = load_audio_16k_mono(wav_path)
            if len(wav) < int(0.5 * TARGET_SR):
                raise ValueError(f"Anchor dosyası çok kısa (<0.5s): {wav_path.name}")
            by_name[wav_path.stem] = embed_waveform(inference, wav)
    finally:
        release_vram(inference, model)

    print(
        f"  -> Anchor hazır: cos(can, calm)={float(np.dot(by_name['cangpt'], by_name['streamer_calm'])):.3f}, "
        f"cos(can, loud)={float(np.dot(by_name['cangpt'], by_name['streamer_loud'])):.3f}, "
        f"cos(calm, loud)={float(np.dot(by_name['streamer_calm'], by_name['streamer_loud'])):.3f}"
    )
    return {
        "cangpt": [by_name[p.stem] for p in can_files],
        "streamer": [by_name[p.stem] for p in str_files],
    }


def transcribe_and_align_whisperx(
    audio_16k: np.ndarray, device: str, batch_size: int
) -> list[dict[str, Any]]:
    """WhisperX large-v3-turbo (TR) + Türkçe wav2vec2 ile kelime zaman damgalarını çıkarır."""
    import whisperx

    compute_type = "float16" if device == "cuda" else "int8"
    print(f"[Aşama 2/4] WhisperX transkripsiyon ({WHISPER_MODEL_NAME}, tr, {compute_type})...")

    asr_model = whisperx.load_model(
        WHISPER_MODEL_NAME,
        device=device,
        compute_type=compute_type,
        language="tr",
    )
    try:
        asr_result = asr_model.transcribe(audio_16k, batch_size=batch_size, language="tr")
    finally:
        release_vram(asr_model)

    asr_segments = asr_result.get("segments", [])
    if not asr_segments:
        print("  [UYARI] WhisperX hiç konuşma segmenti döndürmedi.")
        return []

    print("[Aşama 2/4] Türkçe wav2vec2 kelime hizalama çalıştırılıyor...")
    align_model, align_metadata = whisperx.load_align_model(language_code="tr", device=device)
    try:
        aligned = whisperx.align(
            asr_segments,
            align_model,
            align_metadata,
            audio_16k,
            device,
            return_char_alignments=False,
        )
    finally:
        release_vram(align_model, align_metadata)

    words: list[dict[str, Any]] = []
    for seg in aligned.get("segments", []):
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", seg_start))
        seg_words = seg.get("words", [])
        if not seg_words:
            continue

        # Zaman damgası eksik kalan nadir kelimeleri komşularından enterpole et
        n_words = len(seg_words)
        for idx, w in enumerate(seg_words):
            token = str(w.get("word", "")).strip()
            if not token:
                continue
            w_start = w.get("start")
            w_end = w.get("end")
            if w_start is None or w_end is None:
                frac_s = idx / max(n_words, 1)
                frac_e = (idx + 1) / max(n_words, 1)
                w_start = seg_start + frac_s * max(seg_end - seg_start, 0.05)
                w_end = seg_start + frac_e * max(seg_end - seg_start, 0.05)
            words.append(
                {
                    "word": token,
                    "start": float(w_start),
                    "end": max(float(w_end), float(w_start) + 0.01),
                }
            )

    words.sort(key=lambda x: (x["start"], x["end"]))
    print(f"  -> {len(words)} kelime hizalandı.")
    return words


def run_diarization(
    audio_16k: np.ndarray, hf_token: str, device: str
) -> list[dict[str, Any]]:
    """pyannote/speaker-diarization-3.1 ile konuşmacı segmentlerini çıkarır."""
    from pyannote.audio import Pipeline

    print(f"[Aşama 3/4] Diarization çalıştırılıyor ({DIARIZATION_REPO})...")
    pipeline = _from_pretrained_with_token(Pipeline.from_pretrained, DIARIZATION_REPO, hf_token)
    if pipeline is None:
        raise RuntimeError(
            f"{DIARIZATION_REPO} yüklenemedi. HF_TOKEN ve lisans onayını kontrol edin."
        )
    pipeline.to(torch.device(device))

    waveform = torch.from_numpy(audio_16k).unsqueeze(0)
    try:
        diar_out = pipeline({"waveform": waveform, "sample_rate": TARGET_SR})
    finally:
        release_vram(pipeline, waveform)

    # pyannote.audio 4.x DiarizeOutput veya 3.x Annotation uyumluluğu
    annotation = getattr(diar_out, "speaker_diarization", diar_out)

    turns: list[dict[str, Any]] = []
    for segment, _, raw_speaker in annotation.itertracks(yield_label=True):
        start = float(segment.start)
        end = float(segment.end)
        if end <= start:
            continue
        turns.append(
            {
                "start": start,
                "end": end,
                "raw_speaker": str(raw_speaker),
            }
        )

    turns.sort(key=lambda t: (t["start"], t["end"]))
    print(f"  -> {len(turns)} ham diarization segmenti bulundu.")
    return turns


def mark_overlaps(turns: list[dict[str, Any]], min_overlap_sec: float = 0.05) -> None:
    """Birden fazla konuşmacının çakıştığı segmentleri overlap=True olarak işaretler."""
    n = len(turns)
    for i in range(n):
        turns[i]["overlap"] = False

    for i in range(n):
        s_i, e_i, spk_i = turns[i]["start"], turns[i]["end"], turns[i]["raw_speaker"]
        for j in range(i + 1, n):
            s_j = turns[j]["start"]
            if s_j >= e_i:
                break
            e_j = turns[j]["end"]
            spk_j = turns[j]["raw_speaker"]
            if spk_i == spk_j:
                continue
            ov = min(e_i, e_j) - max(s_i, s_j)
            if ov > min_overlap_sec:
                turns[i]["overlap"] = True
                turns[j]["overlap"] = True


def classify_segments_voiceprint(
    turns: list[dict[str, Any]],
    audio_16k: np.ndarray,
    anchors: dict[str, list[np.ndarray]],
    hf_token: str,
    device: str,
    tau_can: float,
    tau_str: float,
    min_embed_dur: float = 1.2,
) -> list[dict[str, Any]]:
    """Süresi >= min_embed_dur olan segmentlere WeSpeaker kosinüs benzerliği uygular."""
    print("[Aşama 4/4] Segment voiceprint eşleştirmesi yapılıyor (WeSpeaker)...")
    mark_overlaps(turns)

    can_vecs = anchors["cangpt"]
    str_vecs = anchors["streamer"]
    total_samples = len(audio_16k)

    model, inference = load_wespeaker_inference(hf_token, device)
    cluster_votes: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    try:
        for turn in tqdm(turns, desc="Voiceprint Eşleştirme", unit="seg"):
            dur = turn["end"] - turn["start"]
            if dur < min_embed_dur:
                turn["sim_can"] = None
                turn["sim_str"] = None
                turn["speaker"] = None
                continue

            i0 = max(0, int(round(turn["start"] * TARGET_SR)))
            i1 = min(total_samples, int(round(turn["end"] * TARGET_SR)))
            seg_wav = audio_16k[i0:i1]
            if len(seg_wav) < int(0.5 * TARGET_SR):
                turn["sim_can"] = None
                turn["sim_str"] = None
                turn["speaker"] = "OTHER"
                continue

            e_seg = embed_waveform(inference, seg_wav)
            sim_can = float(max(np.dot(e_seg, v) for v in can_vecs))
            sim_str = float(max(np.dot(e_seg, v) for v in str_vecs))

            if sim_can >= tau_can and sim_can > sim_str:
                label = "CANGPT"
            elif sim_str >= tau_str:
                label = "STREAMER"
            else:
                label = "OTHER"

            turn["sim_can"] = round(sim_can, 4)
            turn["sim_str"] = round(sim_str, 4)
            turn["speaker"] = label
            cluster_votes[turn["raw_speaker"]][label] += dur
    finally:
        release_vram(inference, model)

    # 1.2s altındaki çok kısa tepkiler ("oha", "aynen" vb.) için pyannote küme oyu kullan
    cluster_default: dict[str, str] = {}
    for raw_spk, votes in cluster_votes.items():
        total_dur = sum(votes.values())
        if total_dur <= 0:
            cluster_default[raw_spk] = "OTHER"
            continue
        best_label, best_dur = max(votes.items(), key=lambda kv: kv[1])
        if best_label in {"CANGPT", "STREAMER"} and (best_dur / total_dur) >= 0.60:
            cluster_default[raw_spk] = best_label
        else:
            cluster_default[raw_spk] = "OTHER"

    for turn in turns:
        if turn["speaker"] is None:
            turn["speaker"] = cluster_default.get(turn["raw_speaker"], "OTHER")

    return turns


def assign_words_to_segments(
    turns: list[dict[str, Any]],
    words: list[dict[str, Any]],
    max_nearest_gap: float = 0.4,
) -> list[dict[str, Any]]:
    """Kelime zaman damgalarını en yüksek zaman örtüşmesine sahip konuşmacı segmentine atar."""
    seg_words: list[list[str]] = [[] for _ in range(len(turns))]

    for w in words:
        ws, we = w["start"], w["end"]
        w_mid = 0.5 * (ws + we)

        best_idx = -1
        best_overlap = 0.0
        nearest_idx = -1
        nearest_dist = float("inf")

        for idx, turn in enumerate(turns):
            ts, te = turn["start"], turn["end"]
            ov = min(we, te) - max(ws, ts)
            if ov > best_overlap:
                best_overlap = ov
                best_idx = idx
            if best_overlap == 0.0:
                if w_mid < ts:
                    dist = ts - w_mid
                elif w_mid > te:
                    dist = w_mid - te
                else:
                    dist = 0.0
                if dist < nearest_dist:
                    nearest_dist = dist
                    nearest_idx = idx

        if best_idx >= 0:
            seg_words[best_idx].append(w["word"])
        elif nearest_idx >= 0 and nearest_dist <= max_nearest_gap:
            seg_words[nearest_idx].append(w["word"])

    result: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        text = " ".join(seg_words[idx]).strip()
        result.append(
            {
                "start": round(float(turn["start"]), 3),
                "end": round(float(turn["end"]), 3),
                "speaker": turn["speaker"],
                "sim_can": turn["sim_can"],
                "sim_str": turn["sim_str"],
                "overlap": bool(turn["overlap"]),
                "text": text,
            }
        )
    return result


def _collapse_consecutive(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ardışık aynı konuşmacı bloklarını tek turda birleştirir."""
    merged: list[dict[str, Any]] = []
    for t in turns:
        if not merged or merged[-1]["speaker"] != t["speaker"]:
            merged.append(
                {
                    "speaker": t["speaker"],
                    "start": t["start"],
                    "end": t["end"],
                    "text": t["text"],
                    "backchannels": list(t.get("backchannels", [])),
                }
            )
        else:
            prev = merged[-1]
            prev["end"] = max(prev["end"], t["end"])
            prev["text"] = f"{prev['text']} {t['text']}".strip()
            prev["backchannels"].extend(t.get("backchannels", []))
    return merged


def merge_backchannels(
    turns: list[dict[str, Any]],
    max_dur: float = 2.0,
    max_words: int = 3,
) -> list[dict[str, Any]]:
    """İki CANGPT bloğu arasındaki kısa (<2.0s ve <=3 kelime) STREAMER tepkilerini backchannels'a taşır."""
    current = _collapse_consecutive(turns)
    changed = True
    while changed:
        changed = False
        out: list[dict[str, Any]] = []
        i = 0
        n = len(current)
        while i < n:
            if (
                i + 2 < n
                and current[i]["speaker"] == "CANGPT"
                and current[i + 1]["speaker"] == "STREAMER"
                and current[i + 2]["speaker"] == "CANGPT"
            ):
                mid = current[i + 1]
                mid_dur = float(mid["end"]) - float(mid["start"])
                mid_word_count = len(mid["text"].split())
                if mid_dur < max_dur and mid_word_count <= max_words:
                    left = current[i]
                    right = current[i + 2]
                    combined_bc = list(left.get("backchannels", []))
                    combined_bc.append(
                        {
                            "start": mid["start"],
                            "end": mid["end"],
                            "text": mid["text"],
                        }
                    )
                    combined_bc.extend(right.get("backchannels", []))
                    out.append(
                        {
                            "speaker": "CANGPT",
                            "start": left["start"],
                            "end": max(left["end"], right["end"]),
                            "text": f"{left['text']} {right['text']}".strip(),
                            "backchannels": combined_bc,
                        }
                    )
                    i += 3
                    changed = True
                    continue
            out.append(current[i])
            i += 1
        current = _collapse_consecutive(out)
    return current


def load_prepend_messages(config_path: Path, stem: str) -> list[dict[str, str]]:
    """videos.json içinde ilgili video için tanımlı başlangıç mesajlarını okur."""
    if not config_path.exists():
        return []
    video_id = stem[:-6] if stem.endswith("_pilot") else stem
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    for entry in data.get("videos", []):
        if entry.get("video_id") == video_id:
            return list(entry.get("prepend_messages", []))
    return []


def build_dialogues(
    segments: list[dict[str, Any]],
    prepend_messages: list[dict[str, str]],
    session_gap_sec: float = 45.0,
) -> list[dict[str, Any]]:
    """OTHER elenmiş, backchannel birleştirilmiş temiz sohbet oturumları üretir."""
    kept = [
        {
            "speaker": s["speaker"],
            "start": s["start"],
            "end": s["end"],
            "text": s["text"].strip(),
            "backchannels": [],
        }
        for s in segments
        if s["speaker"] in {"CANGPT", "STREAMER"} and s["text"].strip()
    ]
    if not kept and not prepend_messages:
        return []

    cleaned = merge_backchannels(kept)

    # Uzun sessizlik veya kesintilerde yeni sohbet satırına böl (0 ise tek satır)
    sessions: list[list[dict[str, Any]]] = []
    if cleaned:
        current_session: list[dict[str, Any]] = [cleaned[0]]
        for turn in cleaned[1:]:
            gap = float(turn["start"]) - float(current_session[-1]["end"])
            if session_gap_sec > 0 and gap > session_gap_sec:
                sessions.append(current_session)
                current_session = [turn]
            else:
                current_session.append(turn)
        sessions.append(current_session)
    else:
        sessions.append([])

    dialogue_records: list[dict[str, Any]] = []
    for sess_idx, sess in enumerate(sessions):
        messages: list[dict[str, Any]] = []
        if sess_idx == 0 and prepend_messages:
            for pm in prepend_messages:
                messages.append({"role": pm["role"], "content": pm["content"].strip()})

        for turn in sess:
            role = "assistant" if turn["speaker"] == "CANGPT" else "user"
            msg: dict[str, Any] = {"role": role, "content": turn["text"]}
            if turn.get("backchannels"):
                msg["backchannels"] = turn["backchannels"]

            # Prepend sonucu ardışık aynı rol oluşursa tek mesajda birleştir
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] = f"{messages[-1]['content']} {msg['content']}".strip()
                if "backchannels" in msg:
                    messages[-1].setdefault("backchannels", []).extend(msg["backchannels"])
            else:
                messages.append(msg)

        if messages:
            dialogue_records.append({"messages": messages})

    return dialogue_records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Kayıtları UTF-8 JSONL olarak diske yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_review_queue(
    segments: list[dict[str, Any]],
    audio_16k: np.ndarray,
    stem: str,
    output_dir: Path,
    tau_can: float,
    tau_str: float,
    margin: float = 0.08,
    save_clips: bool = True,
) -> list[dict[str, Any]]:
    """Emin olunmayan veya elenmek üzere olan metinli segmentleri manuel inceleme kuyruğuna alır."""
    clips_dir = output_dir / "review_clips" / stem
    if save_clips:
        clips_dir.mkdir(parents=True, exist_ok=True)
        for old in clips_dir.glob("*.wav"):
            old.unlink()

    queue: list[dict[str, Any]] = []
    total_samples = len(audio_16k)

    for idx, seg in enumerate(segments):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue

        spk = seg["speaker"]
        sc = seg.get("sim_can")
        ss = seg.get("sim_str")
        ov = bool(seg.get("overlap", False))
        reasons: list[str] = []

        if spk == "OTHER":
            reasons.append("other_with_text")

        if sc is not None and ss is not None:
            sc_f, ss_f = float(sc), float(ss)
            if abs(sc_f - tau_can) <= margin:
                reasons.append("near_tau_can")
            if abs(ss_f - tau_str) <= margin:
                reasons.append("near_tau_str")
            if max(sc_f, ss_f) >= min(tau_can, tau_str) - margin and abs(sc_f - ss_f) <= margin:
                reasons.append("close_speaker_scores")

        if ov and len(text.split()) >= 2:
            reasons.append("overlap")

        if not reasons:
            continue

        clip_rel: str | None = None
        if save_clips:
            i0 = max(0, int(round(float(seg["start"]) * TARGET_SR)))
            i1 = min(total_samples, int(round(float(seg["end"]) * TARGET_SR)))
            clip_data = audio_16k[i0:i1]
            if len(clip_data) > 0:
                clip_name = f"{len(queue) + 1:03d}_seg{idx:04d}_{spk}_{seg['start']:.1f}s-{seg['end']:.1f}s.wav"
                clip_path = clips_dir / clip_name
                sf.write(str(clip_path), clip_data, TARGET_SR, subtype="PCM_16")
                clip_rel = str(clip_path)

        queue.append(
            {
                "review_id": len(queue) + 1,
                "segment_idx": idx,
                "stem": stem,
                "start": seg["start"],
                "end": seg["end"],
                "duration": round(float(seg["end"]) - float(seg["start"]), 3),
                "auto_speaker": spk,
                "sim_can": sc,
                "sim_str": ss,
                "overlap": ov,
                "reasons": reasons,
                "text": text,
                "clip_path": clip_rel,
                "decision": None,
            }
        )
    return queue


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CanGPT & Yayıncı çekirdek ses madenciliği ve konuşmacı ayrıştırma hattı."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="16 kHz mono vokal WAV dosyası (örn. vocals_16k/25a5sOCzMz0_pilot.wav)",
    )
    parser.add_argument(
        "--tau-can",
        type=float,
        default=0.60,
        help="CanGPT kosinüs benzerlik eşiği (varsayılan: 0.60)",
    )
    parser.add_argument(
        "--tau-str",
        type=float,
        default=0.45,
        help="Yayıncı kosinüs benzerlik eşiği (varsayılan: 0.45)",
    )
    parser.add_argument(
        "--anchors-dir",
        type=Path,
        default=ANCHORS_DIR,
        help="Anchor WAV klasörü (varsayılan: anchors/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="JSONL çıktı klasörü (varsayılan: output/)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=VIDEOS_CONFIG_PATH,
        help="Video yapılandırma dosyası (varsayılan: videos.json)",
    )
    parser.add_argument(
        "--no-prepend",
        action="store_true",
        help="videos.json içindeki prepend_messages eklentisini devre dışı bırakır.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="WhisperX batch boyutu (varsayılan: 16)",
    )
    parser.add_argument(
        "--min-embed-dur",
        type=float,
        default=1.2,
        help="Embedding çıkarılacak minimum segment süresi saniye (varsayılan: 1.2)",
    )
    parser.add_argument(
        "--session-gap-sec",
        type=float,
        default=45.0,
        help="Sohbet oturumu bölme sessizlik eşiği saniye (0 = bölme yok, varsayılan: 45.0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Çalışma cihazı (varsayılan: cuda varsa cuda, yoksa cpu)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        hf_token = get_hf_token()
        audio_16k = load_audio_16k_mono(args.input)
        duration_min = len(audio_16k) / TARGET_SR / 60.0
        print(
            f"[BAŞLADI] {args.input.name} | süre={duration_min:.2f} dk | "
            f"cihaz={args.device} | tau_can={args.tau_can} | tau_str={args.tau_str}"
        )

        # 1. Anchor embedding'leri (WeSpeaker -> VRAM temizliği)
        anchors = extract_anchor_embeddings(args.anchors_dir, hf_token, args.device)

        # 2. Transkripsiyon & kelime hizalama (WhisperX + wav2vec2 -> VRAM temizliği)
        words = transcribe_and_align_whisperx(audio_16k, args.device, args.batch_size)

        # 3. Diarization (pyannote 3.1 -> VRAM temizliği)
        turns = run_diarization(audio_16k, hf_token, args.device)

        # 4. Voiceprint eşleştirme (WeSpeaker -> VRAM temizliği)
        classified_turns = classify_segments_voiceprint(
            turns=turns,
            audio_16k=audio_16k,
            anchors=anchors,
            hf_token=hf_token,
            device=args.device,
            tau_can=args.tau_can,
            tau_str=args.tau_str,
            min_embed_dur=args.min_embed_dur,
        )

        # 5. Kelime eşleştirme & diyalog temizliği
        segments = assign_words_to_segments(classified_turns, words)
        prepend_msgs = [] if args.no_prepend else load_prepend_messages(args.config, args.input.stem)
        dialogues = build_dialogues(
            segments=segments,
            prepend_messages=prepend_msgs,
            session_gap_sec=args.session_gap_sec,
        )

        stem = args.input.stem
        segments_path = args.output_dir / f"{stem}_segments.jsonl"
        dialogues_path = args.output_dir / f"{stem}_dialogues.jsonl"
        review_path = args.output_dir / f"{stem}_review_queue.jsonl"

        review_queue = build_review_queue(
            segments=segments,
            audio_16k=audio_16k,
            stem=stem,
            output_dir=args.output_dir,
            tau_can=args.tau_can,
            tau_str=args.tau_str,
        )

        write_jsonl(segments_path, segments)
        write_jsonl(dialogues_path, dialogues)
        write_jsonl(review_path, review_queue)

        n_can = sum(1 for s in segments if s["speaker"] == "CANGPT")
        n_str = sum(1 for s in segments if s["speaker"] == "STREAMER")
        n_oth = sum(1 for s in segments if s["speaker"] == "OTHER")
        total_msgs = sum(len(d["messages"]) for d in dialogues)
        print(
            f"\n[TAMAMLANDI] {stem}\n"
            f"  Segmentler ({len(segments)}): CANGPT={n_can}, STREAMER={n_str}, OTHER={n_oth}\n"
            f"  Diyaloglar : {len(dialogues)} oturum, toplam {total_msgs} mesaj\n"
            f"  İnceleme   : {len(review_queue)} emin olunmayan / manuel kontrol adayı\n"
            f"  Çıktı 1    : {segments_path}\n"
            f"  Çıktı 2    : {dialogues_path}\n"
            f"  Çıktı 3    : {review_path}"
        )
        return 0
    except Exception as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
