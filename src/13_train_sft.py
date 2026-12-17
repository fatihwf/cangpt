#!/usr/bin/env python3
"""13_train_sft.py — Faz 3 (Aşama 1): Unsloth 4-bit QLoRA SFT eğitimi (Gemma 4 12B).

Mimari & VRAM Hijyeni:
  - Taban model: unsloth/gemma-4-12b-it (4-bit NF4, RTX 5070 Ti 16 GB VRAM)
  - Sadece CanGPT yanıtlarına loss (`train_on_responses_only`, Dayı mesajları maskelenir)
  - Kanonik Gemma 4 non-thinking şablonu (`<|turn>model\n<|channel>thought\n<channel|>`)
    ile eğitim ve çıkarım (inference) dağılımı %100 birebir eşleştirilir.
  - Her epoch sonunda adaptör kaydedilir; eğitim sonunda VRAM tamamen temizlenir.
"""

from __future__ import annotations

import unsloth  # noqa: F401  (Unsloth en başta import edilmelidir)

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastModel
from unsloth.chat_templates import train_on_responses_only

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SFT_DATA_PATH = PROJECT_ROOT / "data" / "training" / "sft_windowed.jsonl"
DEFAULT_OUT_DIR = PROJECT_ROOT / "training_outputs" / "v1_sft"
DEFAULT_BASE_MODEL = "unsloth/gemma-4-12b-it"


def format_gemma4_non_thinking(messages: list[dict[str, str]]) -> str:
    """Gemma 4 non-thinking çıkarım şablonuyla birebir uyumlu eğitim metni üretir."""
    parts: list[str] = ["<bos>"]
    for m in messages:
        role = m["role"]
        content = m["content"].strip()
        if role == "system":
            parts.append(f"<|turn>system\n{content}<turn|>\n")
        elif role == "user":
            parts.append(f"<|turn>user\n{content}<turn|>\n")
        elif role == "assistant":
            parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{content}<turn|>\n")
    return "".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="CanGPT Gemma 4 12B QLoRA SFT Eğitimi")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data", type=Path, default=SFT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "training_outputs" / "v1_sft_clean")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[SFT] Başlıyor -> model={args.base_model} | epochs={args.epochs} | lr={args.lr} | r={args.lora_r}", flush=True)

    raw_rows = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    formatted_rows = [{"text": format_gemma4_non_thinking(r["messages"])} for r in raw_rows]
    dataset = Dataset.from_list(formatted_rows)
    print(f"[SFT] Veri yüklendi: {len(dataset)} pencere", flush=True)

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        random_state=args.seed,
        use_rslora=False,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        max_grad_norm=args.max_grad_norm,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        logging_steps=1,
        save_strategy="epoch",
        seed=args.seed,
        report_to="none",
        dataset_num_proc=1,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=dataset,
        args=sft_config,
    )

    # Yalnızca CanGPT (model) cevaplarından loss hesapla
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n<|channel>thought\n<channel|>",
        tokenizer=tok,
    )

    # Maskeleme doğrulaması (ilk örnekte -100 olmayan token yüzdesi ve önizleme)
    sample0 = trainer.train_dataset[0]
    labels0 = sample0["labels"]
    total_toks = len(labels0)
    unmasked = [tid for tid in labels0 if tid != -100]
    print(
        f"[MASKE DOĞRULAMA] Örnek 0: {len(unmasked)}/{total_toks} token aktif "
        f"({100.0 * len(unmasked) / max(total_toks, 1):.1f}% CanGPT yanıtı)",
        flush=True,
    )
    assert len(unmasked) > 0, "HATA: train_on_responses_only tüm tokenları maskeledi!"
    preview_unmasked = tok.decode(unmasked[:60], skip_special_tokens=False)
    print(f"[MASKE ÖNİZLEME] {preview_unmasked!r}", flush=True)

    train_result = trainer.train()
    print(f"[SFT BİTTİ] Loss={train_result.training_loss:.4f} | Süre={time.time() - t0:.1f}s", flush=True)

    final_dir = args.output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    summary = {
        "base_model": args.base_model,
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "windows": len(dataset),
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
