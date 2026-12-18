#!/usr/bin/env python3
"""app/merge_arbor_lora.py — Resmi Anka-TTS taban modeli ile CanGPT Arbor LoRA Step 500 adaptörünü CPU'da birleştirir.

Kullanım:
    python app/merge_arbor_lora.py --base-dir <anka_base> --lora-dir <assets/arbor_lora> --out-dir <merged_out>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import torch
from safetensors.torch import load_file, save_file


def merge_anka_arbor_lora(base_dir: Path, lora_dir: Path, out_dir: Path) -> Path:
    t0 = time.time()
    base_ckpt = base_dir / "model.safetensors"
    lora_ckpt = lora_dir / "adapter_model.safetensors"
    lora_cfg_path = lora_dir / "adapter_config.json"

    if not base_ckpt.exists():
        raise FileNotFoundError(f"Anka-TTS taban ağırlığı bulunamadı: {base_ckpt}")
    if not lora_ckpt.exists() or not lora_cfg_path.exists():
        raise FileNotFoundError(f"CanGPT Arbor LoRA adaptörü bulunamadı: {lora_dir}")

    cfg = json.loads(lora_cfg_path.read_text(encoding="utf-8"))
    r = float(cfg.get("r", 32))
    alpha = float(cfg.get("lora_alpha", 64))
    scale = alpha / r

    print(f"[MERGE] Taban ağırlık yükleniyor: {base_ckpt.name}...", flush=True)
    base_sd = load_file(str(base_ckpt), device="cpu")
    print(f"[MERGE] Arbor LoRA yükleniyor (r={int(r)}, alpha={int(alpha)}, scale={scale:.2f})...", flush=True)
    lora_sd = load_file(str(lora_ckpt), device="cpu")

    # PEFT anahtarlarını grupla: base_model.model.<mod>.lora_A.weight -> ema_model.transformer.<mod>.weight
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if ".lora_A." in k:
            prefix = k.split(".lora_A.")[0]
            pairs.setdefault(prefix, {})["A"] = v
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.")[0]
            pairs.setdefault(prefix, {})["B"] = v

    merged_count = 0
    for prefix, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        sub = prefix
        for strip_prefix in ("base_model.model.", "base_model."):
            if sub.startswith(strip_prefix):
                sub = sub[len(strip_prefix):]
                break
        target_key = f"ema_model.transformer.{sub}.weight"
        if target_key not in base_sd:
            raise KeyError(f"Hedef katman taban modelde bulunamadı: {target_key}")

        orig = base_sd[target_key]
        orig_dtype = orig.dtype
        delta = (ab["B"].float() @ ab["A"].float()) * scale
        base_sd[target_key] = (orig.float() + delta).to(orig_dtype).contiguous()
        merged_count += 1

    if merged_count == 0:
        raise RuntimeError("Hiçbir LoRA katmanı birleştirilemedi!")

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = out_dir / "model.safetensors.tmp"
    final_ckpt = out_dir / "model.safetensors"
    print(f"[MERGE] {merged_count} katman birleştirildi, kaydediliyor -> {final_ckpt}...", flush=True)
    save_file(base_sd, str(tmp_ckpt))
    tmp_ckpt.replace(final_ckpt)

    if (base_dir / "vocab.txt").exists():
        shutil.copy2(base_dir / "vocab.txt", out_dir / "vocab.txt")
    if (lora_dir / "arbor_ref_24k.wav").exists():
        shutil.copy2(lora_dir / "arbor_ref_24k.wav", out_dir / "arbor_ref_24k.wav")

    print(f"[MERGE] Tamamlandı ({time.time() - t0:.1f}s) -> {out_dir}", flush=True)
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Anka-TTS + CanGPT Arbor LoRA CPU birleştirici")
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--lora-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    merge_anka_arbor_lora(args.base_dir, args.lora_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
