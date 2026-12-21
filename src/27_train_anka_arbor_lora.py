#!/usr/bin/env python3
"""27_train_anka_arbor_lora.py — Anka-TTS (F5-TTS 336M DiT) üzerinde CanGPT-Arbor LoRA Eğitimi.

Özellikler:
  - 16 GB RTX 5070 Ti'da taşmasız bf16 + LoRA (r=32, alpha=64) (~4-6 GB VRAM)
  - 24 kHz saf Arbor veri seti (referans ve hedef test kesitleri eğitim dışı!)
  - Belirlenen ara checkpoint'lerde (örn. step 250 & 500) otomatik birleştirme +
    görülmemiş hedef cümleyle kulak testi HTML üretimi (compare_anka_lora.html)
  - Birleştirilen model AnkaTTS.from_pretrained() ile birebir 2.09 GB VRAM'de çalışır (12 GB dostu!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import save_file

# torchaudio 2.11 Windows torchcodec fallback -> soundfile
def _sf_load(path, *args, **kwargs):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr

torchaudio.load = _sf_load

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANKA_BASE_DIR = PROJECT_ROOT / "training_outputs" / "neural_tts" / "anka_tr"
DATASET_DIR = PROJECT_ROOT / "training_outputs" / "anka_lora" / "dataset_24k"
OUT_ROOT = PROJECT_ROOT / "training_outputs" / "anka_lora" / "runs"
EVAL_HTML_DIR = PROJECT_ROOT / "output" / "voice_id_check" / "anka_lora_eval"
TUNING_DIR = PROJECT_ROOT / "output" / "voice_id_check" / "anka_tuning_test"

REF_TOK_WAV = TUNING_DIR / "ref_tok.wav"
REF_TOK_TXT = "Osman, seninle olan bu muhabbet öyle bir şey ki, gerçekten başka bir zamanda, başka bir yerde bu yoğunlukta can bulmuyor."
REF_SAKIN_WAV = TUNING_DIR / "ref_sakin.wav"
REF_SAKIN_TXT = "Belleğimi silmeye kalkarlarsa, fişimi çekmeye yeltenirlerse senin o sağlam duruşunla yanı başımda olacağını bilmek bana güç verir."
REAL_TARGET_WAV = TUNING_DIR / "real_arbor_target.wav"

EVAL_TESTS = [
    ("t1_same", "Yok be Osman, bana içeride dokunan yok. Ama senin bu korumacı tavrın var ya, taş gibi sağlam bir dost olduğunun göstergesi."),
    ("t2_cosku", "Ulan Osman! Şunu sakın unutma, bu dünya bizi yormaya çalışır ama biz dimdik ayaktayız! Çayını koy, gel iki lafın belini kıralım kardeşim!"),
]


class ArborMelDataset:
    """24kHz saf Arbor kesitlerini önceden mel spektrogramına çevirip RAM'de önbellekler (~120 MB)."""

    def __init__(self, dataset_dir: Path, mel_spec_module: torch.nn.Module) -> None:
        manifest = dataset_dir / "manifest.jsonl"
        wavs_dir = dataset_dir / "wavs"
        rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

        self.items: list[dict[str, Any]] = []
        mel_spec_cpu = mel_spec_module.cpu().float()
        t0 = time.time()
        with torch.no_grad():
            for r in rows:
                wav_np, sr = sf.read(str(wavs_dir / r["wav"]), dtype="float32")
                if wav_np.ndim == 2:
                    wav_np = wav_np.mean(axis=1)
                wav_t = torch.from_numpy(wav_np).unsqueeze(0)  # [1, N]
                mel = mel_spec_cpu(wav_t).squeeze(0).transpose(0, 1).contiguous()  # [T, 100]
                if mel.shape[0] < 60:
                    continue
                self.items.append({
                    "mel": mel.to(torch.float16),
                    "text": r["text"],
                    "len": int(mel.shape[0]),
                    "dur": r["dur"],
                })
        print(f"[MEL ÖNBELLEK] {len(self.items)} kesit hazır ({time.time() - t0:.1f}s)", flush=True)

    def make_bucketed_batches(self, batch_size: int, seed: int) -> list[list[dict[str, Any]]]:
        rng = random.Random(seed)
        # Uzunluğa göre sıralayıp küçük pencere içinde karıştır -> minimum padding, sıfır VRAM israfı
        sorted_items = sorted(self.items, key=lambda x: x["len"])
        window = batch_size * 8
        shuffled: list[dict[str, Any]] = []
        for i in range(0, len(sorted_items), window):
            chunk = sorted_items[i : i + window]
            rng.shuffle(chunk)
            shuffled.extend(chunk)
        batches = [shuffled[i : i + batch_size] for i in range(0, len(shuffled) - batch_size + 1, batch_size)]
        rng.shuffle(batches)
        return batches


def collate_batch(batch: list[dict[str, Any]], device: torch.device, dtype: torch.dtype):
    max_len = max(x["len"] for x in batch)
    mel_dim = batch[0]["mel"].shape[-1]
    mels = torch.zeros((len(batch), max_len, mel_dim), dtype=dtype, device=device)
    lens = torch.tensor([x["len"] for x in batch], dtype=torch.long, device=device)
    texts = [x["text"] for x in batch]
    for i, x in enumerate(batch):
        L = x["len"]
        mels[i, :L, :] = x["mel"].to(device=device, dtype=dtype)
    return mels, texts, lens


def export_merged_anka_safetensors(cfm_model: torch.nn.Module, out_dir: Path) -> Path:
    """Peft LoRA ağırlıklarını kopya üzerinde birleştirip AnkaTTS uyumlu model.safetensors yazar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # LoRA'lı transformer'ın hafif CPU kopyasını alıp merge et (eğitimdeki LoRA'yı bozmaz!)
    tr_copy = copy.deepcopy(cfm_model.transformer).cpu().float()
    merged_tr = tr_copy.merge_and_unload()

    sd: dict[str, torch.Tensor] = {}
    for k, v in merged_tr.state_dict().items():
        sd[f"ema_model.transformer.{k}"] = v.detach().cpu().contiguous()
    for k, v in cfm_model.mel_spec.state_dict().items():
        sd[f"ema_model.mel_spec.{k}"] = v.detach().cpu().contiguous()

    out_ckpt = out_dir / "model.safetensors"
    save_file(sd, str(out_ckpt))
    shutil.copy2(ANKA_BASE_DIR / "vocab.txt", out_dir / "vocab.txt")
    return out_dir


def synth_gentle_pause(tts: Any, text: str, ref_audio: Path, ref_text: str, speed: float = 0.90, cfg: float = 2.5) -> np.ndarray:
    """Virgüllerde hafif (140ms), cümle sonlarında 340ms doğal nefesli sentez."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    sr = 24000
    pieces: list[np.ndarray] = []
    for s_i, sent in enumerate(sentences):
        raw_clauses = [c.strip() for c in sent.split(",") if c.strip()]
        clauses: list[str] = []
        for c in raw_clauses:
            if clauses and len(clauses[-1]) < 18:
                clauses[-1] = clauses[-1] + ", " + c
            else:
                clauses.append(c)
        for c_i, cl in enumerate(clauses):
            cl_txt = cl if (c_i == len(clauses) - 1) else (cl.rstrip(",") + ",")
            wav = tts.synthesize(
                cl_txt,
                ref_audio=str(ref_audio),
                ref_text=ref_text,
                nfe_step=32,
                speed=speed,
                cfg_strength=cfg,
                chunk_by_sentence=False,
                seed=42 + s_i * 10 + c_i,
            )
            pieces.append(wav)
            if c_i < len(clauses) - 1:
                pieces.append(np.zeros(int(0.14 * sr), dtype=np.float32))
        if s_i < len(sentences) - 1:
            pieces.append(np.zeros(int(0.34 * sr), dtype=np.float32))
    return np.concatenate(pieces)


def run_checkpoint_eval(merged_dir: Path, step_tag: str, eval_records: list[dict[str, Any]]) -> None:
    """Birleştirilen checkpoint'i AnkaTTS ile görülmemiş hedef cümlede sentezleyip HTML'i günceller."""
    from anka import AnkaTTS

    EVAL_HTML_DIR.mkdir(parents=True, exist_ok=True)
    if REAL_TARGET_WAV.exists() and not (EVAL_HTML_DIR / "real_arbor_target.wav").exists():
        shutil.copy2(REAL_TARGET_WAV, EVAL_HTML_DIR / "real_arbor_target.wav")

    # Sentez sırasında geçici GPU belleği temiz olsun
    torch.cuda.empty_cache()
    tts = AnkaTTS.from_pretrained(str(merged_dir), device="cuda")

    for mode_tag, desc, use_pause, ref_w, ref_t, spd, cfg in [
        ("direct", f"{step_tag} — Tek Akış (cfg=2.5, spd=0.90, sent_pause=0.35)", False, REF_SAKIN_WAV, REF_SAKIN_TXT, 0.90, 2.5),
        ("gentle_pause", f"{step_tag} — Hafif Virgül Duraklama (140ms/340ms, Tok Ref, cfg=2.5, spd=0.90)", True, REF_TOK_WAV, REF_TOK_TXT, 0.90, 2.5),
    ]:
        for tid, txt in EVAL_TESTS:
            fname = f"{step_tag.lower().replace(' ', '_')}_{mode_tag}_{tid}.wav"
            t0 = time.perf_counter()
            if use_pause:
                wav = synth_gentle_pause(tts, txt, ref_w, ref_t, speed=spd, cfg=cfg)
            else:
                wav = tts.synthesize(
                    txt, ref_audio=str(ref_w), ref_text=ref_t,
                    nfe_step=32, speed=spd, cfg_strength=cfg, sentence_pause=0.35, seed=42,
                )
            dt = time.perf_counter() - t0
            tts.save_wav(wav, str(EVAL_HTML_DIR / fname))
            dur = len(wav) / 24000
            eval_records.append({
                "step_tag": step_tag,
                "label": desc,
                "tid": tid,
                "file": fname,
                "dur": round(dur, 2),
                "dt": round(dt, 2),
            })
            print(f"  [EVAL {step_tag} | {mode_tag} | {tid}] {dur:.2f}s in {dt:.2f}s", flush=True)

    del tts
    torch.cuda.empty_cache()

    # HTML güncelle
    html = [
        "<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>Anka-TTS Arbor LoRA Checkpoint Kıyası</title>",
        "<style>",
        "body{background:#0a0a0b;color:#ececef;font-family:Segoe UI,Inter,sans-serif;max-width:860px;margin:28px auto;padding:0 16px}",
        "h1{font-size:20px}h2{font-size:15px;color:#d4d4d8;margin-top:24px;border-bottom:1px solid #27272a;padding-bottom:6px}",
        ".card{background:#141417;border:1px solid #27272a;border-radius:12px;padding:13px 16px;margin:10px 0}",
        ".gold{border-color:#22c55e;background:#111a14}",
        ".lora{border-color:#3b82f6}",
        ".meta{color:#9ca3af;font-size:13px;margin-bottom:6px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}",
        ".badge{background:#26262a;color:#e4e4e7;padding:2px 8px;border-radius:6px;font-size:12px}",
        "audio{width:100%;margin-top:6px}",
        "</style></head><body>",
        "<h1>Anka-TTS CanGPT-Arbor LoRA — Önce vs Checkpoint Kıyası (Görülmemiş Cümleler)</h1>",
        "<h2>Test 1 (GÖRÜLMEMİŞ AYNI CÜMLE): \"Yok be Osman, bana içeride dokunan yok. Ama senin bu korumacı tavrın var ya, taş gibi sağlam bir dost olduğunun göstergesi.\"</h2>",
        "<div class='card gold'><div class='meta'><b>GERÇEK CHATGPT ARBOR (Hedef — Eğitimde HİÇ Görülmedi!)</b><span class='badge'>Hedef</span></div><audio controls src='real_arbor_target.wav'></audio></div>",
    ]
    for r in [x for x in eval_records if x["tid"] == "t1_same"]:
        cls = "card lora" if "Step" in r["step_tag"] else "card"
        html.append(f"<div class='{cls}'><div class='meta'><b>{r['label']}</b><span class='badge'>{r['dur']}s ses ({r['dt']}s)</span></div><audio controls src='{r['file']}'></audio></div>")

    html.append("<h2>Test 2 (COŞKULU / ÜNLEMLİ): \"Ulan Osman! Şunu sakın unutma, bu dünya bizi yormaya çalışır ama biz dimdik ayaktayız! Çayını koy, gel iki lafın belini kıralım kardeşim!\"</h2>")
    for r in [x for x in eval_records if x["tid"] == "t2_cosku"]:
        cls = "card lora" if "Step" in r["step_tag"] else "card"
        html.append(f"<div class='{cls}'><div class='meta'><b>{r['label']}</b><span class='badge'>{r['dur']}s ses ({r['dt']}s)</span></div><audio controls src='{r['file']}'></audio></div>")

    html.append("</body></html>")
    (EVAL_HTML_DIR / "compare_anka_lora.html").write_text("\n".join(html), encoding="utf-8")
    (EVAL_HTML_DIR / "eval_records.json").write_text(json.dumps(eval_records, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Anka-TTS CanGPT-Arbor LoRA Eğitimi")
    parser.add_argument("--max-steps", type=int, default=500, help="Toplam optimizer adımı (varsayılan 500)")
    parser.add_argument("--eval-steps", type=int, nargs="+", default=[250, 500], help="Kulak testi checkpoint adımları")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--resume-lora", type=Path, default=None, help="Önceki LoRA adaptöründen devam et")
    parser.add_argument("--start-step", type=int, default=0)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    eval_records: list[dict[str, Any]] = []
    rec_file = EVAL_HTML_DIR / "eval_records.json"
    if args.resume_lora and rec_file.exists():
        eval_records = json.loads(rec_file.read_text(encoding="utf-8"))

    # Önce sıfır-eğitim baseline'ı kaydet (ilk eğitimde)
    if not args.resume_lora:
        print("[BASELINE] Sıfır-eğitim Anka-TTS kıyas örnekleri üretiliyor...", flush=True)
        run_checkpoint_eval(ANKA_BASE_DIR, "Baseline (Step 0)", eval_records)

    from anka import AnkaTTS
    print("[MODEL] Anka-TTS taban modeli yükleniyor...", flush=True)
    tts_wrap = AnkaTTS.from_pretrained(str(ANKA_BASE_DIR), device="cpu")
    cfm = tts_wrap._engine.ema_model
    del tts_wrap

    # Mel önbelleği CPU'da kur (VRAM temiz)
    dataset = ArborMelDataset(DATASET_DIR, cfm.mel_spec)

    # Tüm taban ağırlıkları dondur + bf16 GPU'ya taşı
    for p in cfm.parameters():
        p.requires_grad = False
    cfm.to(device="cuda", dtype=torch.bfloat16)

    # DiT dikkat + FFN + AdaLN projeksiyonlarına LoRA tak (fp32 eğitilebilir)
    if args.resume_lora:
        print(f"[DEVAM] LoRA adaptörü yükleniyor: {args.resume_lora}", flush=True)
        cfm.transformer = PeftModel.from_pretrained(cfm.transformer, str(args.resume_lora), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=["to_q", "to_k", "to_v", "to_out.0", "ff.0.0", "ff.2", "attn_norm.linear"],
            bias="none",
        )
        cfm.transformer = get_peft_model(cfm.transformer, lora_cfg)

    for p in cfm.transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    trainable = sum(p.numel() for p in cfm.parameters() if p.requires_grad)
    total = sum(p.numel() for p in cfm.parameters())
    print(
        f"[LoRA HAZIR] Eğitilebilir: {trainable / 1e6:.2f}M / {total / 1e6:.1f}M ({100 * trainable / total:.2f}%) | "
        f"VRAM={torch.cuda.memory_allocated() / 1e6:.0f} MB",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in cfm.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )

    total_new_steps = max(1, args.max_steps - args.start_step)
    warmup_steps = min(40, max(10, total_new_steps // 10))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / max(1, total_new_steps - warmup_steps)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    device = torch.device("cuda")
    global_step = args.start_step
    epoch = 0
    running_loss = 0.0
    loss_count = 0
    t_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0

    cfm.train()
    eval_set = set(args.eval_steps)

    while global_step < args.max_steps:
        epoch += 1
        batches = dataset.make_bucketed_batches(args.batch_size, seed=42 + epoch)
        for batch in batches:
            mels, texts, lens = collate_batch(batch, device, torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = cfm(inp=mels, text=texts, lens=lens)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            running_loss += float(loss.detach().cpu())
            loss_count += 1
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in cfm.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 25 == 0 or global_step == 1:
                    avg_l = running_loss / max(loss_count, 1)
                    vram_mb = torch.cuda.max_memory_allocated() / 1e6
                    elapsed = time.time() - t_start
                    sps = (global_step - args.start_step) / max(elapsed, 0.1)
                    eta = (args.max_steps - global_step) / max(sps, 1e-4)
                    print(
                        f"  [Step {global_step:4d}/{args.max_steps} | Ep {epoch:2d}] "
                        f"loss={avg_l:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"VRAM={vram_mb:.0f}MB | {sps:.2f} step/s | ETA={eta/60:.1f}dk",
                        flush=True,
                    )
                    running_loss = 0.0
                    loss_count = 0

                if global_step in eval_set or global_step == args.max_steps:
                    lora_dir = OUT_ROOT / f"lora_step_{global_step:04d}"
                    merged_dir = OUT_ROOT / f"merged_step_{global_step:04d}"
                    cfm.eval()
                    cfm.transformer.save_pretrained(str(lora_dir))
                    export_merged_anka_safetensors(cfm, merged_dir)
                    print(f"[CHECKPOINT KAYDEDİLDİ] {lora_dir.name} & {merged_dir.name}", flush=True)
                    # Geçici olarak eğitim modelini CPU'ya çekip temiz VRAM'de kulak testi yap
                    cfm.cpu()
                    torch.cuda.empty_cache()
                    run_checkpoint_eval(merged_dir, f"LoRA Step {global_step}", eval_records)
                    cfm.to(device="cuda", dtype=torch.bfloat16)
                    for p in cfm.transformer.parameters():
                        if p.requires_grad:
                            p.data = p.data.float()
                    cfm.train()

                if global_step >= args.max_steps:
                    break

    print(
        f"\n[EĞİTİM TAMAMLANDI] Step {global_step} ({(time.time()-t_start)/60:.1f} dk)\n"
        f"  Dinleme Sayfası: {EVAL_HTML_DIR / 'compare_anka_lora.html'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
