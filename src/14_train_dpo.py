#!/usr/bin/env python3
"""14_train_dpo.py — Faz 3 (Aşama 2): A/B DPO eğitimi (v2_dpo_cold vs v2_dpo_context).

`v1_sft` adaptörü üzerine iki farklı DPO tercih veri setiyle ayrı ayrı eğitim yapar:
  - Deney A (`dpo_cold.jsonl`):  rejected = soğuk / bağlamsız ham Gemma 4 12B cevabı
  - Deney B (`dpo_context.jsonl`): rejected = sistem promptlu + geçmişli ham Gemma 4 12B cevabı

`PatchDPOTrainer()` ile Unsloth bellek optimizasyonu kullanılır (16 GB VRAM dostu,
ref_model bellekte kopyalanmadan PEFT adaptörü geçici kapatılarak referans log-prob hesaplanır).
"""

from __future__ import annotations

import unsloth  # noqa: F401  (Unsloth en başta import edilmelidir)

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from trl import DPOConfig, DPOTrainer
from unsloth import FastModel, PatchDPOTrainer

PatchDPOTrainer()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = "unsloth/gemma-4-12b-it"
DEFAULT_SFT_ADAPTER = PROJECT_ROOT / "training_outputs" / "v1_sft_clean" / "final_adapter"


def main() -> int:
    parser = argparse.ArgumentParser(description="CanGPT DPO Eğitimi (v1_sft adaptörü üzerine)")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sft-adapter", type=Path, default=DEFAULT_SFT_ADAPTER)
    parser.add_argument("--data", type=Path, required=True, help="dpo_cold.jsonl veya dpo_context.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    print(
        f"[DPO] Başlıyor -> data={args.data.name} | sft={args.sft_adapter} | "
        f"epochs={args.epochs} | lr={args.lr} | beta={args.beta}",
        flush=True,
    )

    rows = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_rows = [
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in rows
    ]
    dataset = Dataset.from_list(dpo_rows)
    print(f"[DPO] Veri yüklendi: {len(dataset)} tercih çifti", flush=True)

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_length,
        load_in_4bit=True,
        dtype=None,
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # v1_sft LoRA adaptörünü eğitilebilir şekilde yükle
    model = PeftModel.from_pretrained(model, str(args.sft_adapter), is_trainable=True)
    FastModel.for_training(model)
    model.print_trainable_parameters()

    # Double-BOS koruması (tokenizer otomatik BOS ekliyorsa baştaki <bos>'u kaldır)
    sample_ids = tok.encode(dpo_rows[0]["prompt"], add_special_tokens=True)
    if len(sample_ids) >= 2 and sample_ids[0] == tok.bos_token_id and sample_ids[1] == tok.bos_token_id:
        print("[DPO] Çift BOS tespit edildi -> prompt başındaki <bos> temizleniyor.", flush=True)
        for r in dpo_rows:
            if r["prompt"].startswith("<bos>"):
                r["prompt"] = r["prompt"][len("<bos>"):]
        dataset = Dataset.from_list(dpo_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dpo_config = DPOConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        max_grad_norm=0.5,
        beta=args.beta,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=True,
        fp16=False,
        max_length=args.max_length,
        logging_steps=1,
        save_strategy="epoch",
        seed=args.seed,
        report_to="none",
        dataset_num_proc=1,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT adaptörlü modelde TRL referans modeli adaptörü kapatarak ücretsiz hesaplar
        args=dpo_config,
        train_dataset=dataset,
        processing_class=tok,
    )

    train_result = trainer.train()
    print(f"[DPO BİTTİ] Loss={train_result.training_loss:.4f} | Süre={time.time() - t0:.1f}s", flush=True)

    final_dir = args.output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    summary = {
        "base_model": args.base_model,
        "sft_adapter": str(args.sft_adapter),
        "data": str(args.data),
        "pairs": len(dataset),
        "epochs": args.epochs,
        "lr": args.lr,
        "beta": args.beta,
        "training_loss": float(train_result.training_loss),
        "elapsed_sec": round(time.time() - t0, 1),
        "log_history": trainer.state.log_history,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[KAYDEDİLDİ] {final_dir}", flush=True)

    del trainer, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
