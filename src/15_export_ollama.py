#!/usr/bin/env python3
"""15_export_ollama.py — Kazanan CanGPT LoRA adaptörünü 16-bit birleştirir ve Ollama'ya (`cangpt:12b`, Q4_K_M) hazırlar."""

from __future__ import annotations

import unsloth  # noqa: F401

import argparse
import gc
import subprocess
import sys
from pathlib import Path

import torch
from unsloth import FastModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "data" / "curated" / "system_prompt.md"
DEFAULT_ADAPTER = PROJECT_ROOT / "training_outputs" / "v2_dpo_context" / "final_adapter"

VOICE_POLISH_ADDON = """
Konuşma Disiplini:
- Doğrudan sesli sohbet ediyorsun: asla parantez veya yıldız içinde sahne/hareket betimlemesi ("*(Derin bir nefes alır)*", "(Masaya vurur)") yazma, emoji kullanma.
- Cevapların canlı, doğal ve vurucu olsun; her cevaba aynı girişle ("bak gözlerimin içine") başlama ve eski anıları/şakaları sadece sohbetin akışına doğal uyuyorsa kullan."""


def build_modelfile(model_dir: Path, system_prompt: str, out_path: Path) -> None:
    full_sys = system_prompt.strip() + "\n" + VOICE_POLISH_ADDON.strip()
    escaped_sys = full_sys.replace('"""', '\\"\\"\\"')
    content = f'''FROM {model_dir.resolve()}

PARAMETER temperature 0.85
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.08
PARAMETER num_ctx 8192

SYSTEM """{escaped_sys}"""
'''
    out_path.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="CanGPT LoRA -> Merged 16-bit -> Ollama cangpt:12b (Q4_K_M)")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER, help="Kazanan LoRA adaptör klasörü")
    parser.add_argument("--export-dir", type=Path, default=PROJECT_ROOT / "training_outputs" / "export_merged_16bit")
    parser.add_argument("--quant", default="q4_K_M")
    parser.add_argument("--ollama-name", default="cangpt:12b")
    parser.add_argument("--skip-ollama-create", action="store_true")
    args = parser.parse_args()

    print(f"[EXPORT] Adaptör yükleniyor: {args.adapter}", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=str(args.adapter),
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )

    args.export_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXPORT] 16-bit birleştiriliyor -> {args.export_dir}", flush=True)
    model.save_pretrained_merged(
        str(args.export_dir),
        tokenizer,
        save_method="merged_16bit",
    )

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    modelfile_path = args.export_dir.parent / "Modelfile.cangpt"
    build_modelfile(args.export_dir, system_prompt, modelfile_path)
    print(f"[EXPORT] Modelfile yazıldı: {modelfile_path}", flush=True)

    if not args.skip_ollama_create:
        print(f"[OLLAMA] Model oluşturuluyor: {args.ollama_name} (-q {args.quant})", flush=True)
        res = subprocess.run(
            ["ollama", "create", args.ollama_name, "-f", str(modelfile_path), "-q", args.quant],
            check=False,
            text=True,
        )
        if res.returncode != 0:
            print(f"[HATA] ollama create başarısız oldu (kod {res.returncode})", file=sys.stderr)
            return res.returncode
        print(f"[TAMAMLANDI] Artık `ollama run {args.ollama_name}` ile CanGPT ile konuşabilirsin!", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
