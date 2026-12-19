#!/usr/bin/env python3
"""app/jina_embedder.py — Hafif CPU ONNX INT8 Embedding Motoru (`jina-embeddings-v5-text-nano-retrieval`).

Özellikler:
- `239M` parametre, `768`-boyut, ONNX INT8 (~`252 MB` disk, ~`62 MB` ek RAM, **`0 MB` GPU VRAM**).
- `sentence-transformers` bağımlılığı gerektirmez (yalnızca `onnxruntime` + `tokenizers` + `numpy`).
- Windows ONNX Runtime external-data symlink kontrolünü güvenle aşmak için `.onnx` ve
  `.onnx_data` dosyalarını aynı gerçek klasörde tutar (`runtime/models/jina_v5_nano` veya
  `~/.cache/cangpt/jina_v5_nano`).
- Resmi `Query: ` / `Document: ` öneklerini uygular; eski `"query: "` / `"passage: "` öneklerini
  otomatik dönüştürür.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JINA_REPO_ID = "jinaai/jina-embeddings-v5-text-nano-retrieval"
PORTABLE_JINA_DIR = PROJECT_ROOT / "runtime" / "models" / "jina_v5_nano"
LOCAL_CACHE_JINA_DIR = Path.home() / ".cache" / "cangpt" / "jina_v5_nano"

REQUIRED_FILES: tuple[tuple[str, str], ...] = (
    ("onnx/model_quantized.onnx", "model_quantized.onnx"),
    ("onnx/model_quantized.onnx_data", "model_quantized.onnx_data"),
    ("tokenizer.json", "tokenizer.json"),
)


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.maximum(norms, 1e-12)


def _normalize_prefix(text: str) -> str:
    """Resmi Jina v5 önekine normalize eder (eski e5 önekleriyle geriye dönük uyumlu)."""
    if text.startswith("Query: ") or text.startswith("Document: "):
        return text
    if text.startswith("query: "):
        return "Query: " + text[7:]
    if text.startswith("passage: "):
        return "Document: " + text[9:]
    return "Document: " + text


def _has_complete_dir(folder: Path) -> bool:
    return all((folder / local_name).exists() for _, local_name in REQUIRED_FILES)


def resolve_jina_model_dir(model_dir: Path | None = None, local_files_only: bool = False) -> Path:
    """ONNX + external data dosyalarının aynı gerçek dizinde bulunduğunu garanti eder."""
    if model_dir is not None and _has_complete_dir(model_dir):
        return model_dir
    if _has_complete_dir(PORTABLE_JINA_DIR):
        return PORTABLE_JINA_DIR
    if _has_complete_dir(LOCAL_CACHE_JINA_DIR):
        return LOCAL_CACHE_JINA_DIR

    from huggingface_hub import hf_hub_download

    target = model_dir or LOCAL_CACHE_JINA_DIR
    target.mkdir(parents=True, exist_ok=True)
    for repo_path, local_name in REQUIRED_FILES:
        dst = target / local_name
        if dst.exists():
            continue
        try:
            src = hf_hub_download(
                repo_id=JINA_REPO_ID,
                filename=repo_path,
                local_files_only=local_files_only,
            )
        except Exception:
            if local_files_only:
                raise
            src = hf_hub_download(repo_id=JINA_REPO_ID, filename=repo_path)
        shutil.copy2(src, dst)
    return target


class JinaOnnxEmbedder:
    """CPU üzerinde çalışan, düşük RAM'li ONNX INT8 Jina v5 Nano Retrieval embedding sarmalayıcısı."""

    def __init__(
        self,
        model_dir: Path | None = None,
        max_length: int = 512,
        num_threads: int | None = None,
        local_files_only: bool = False,
    ) -> None:
        try:
            resolved = resolve_jina_model_dir(model_dir=model_dir, local_files_only=True if local_files_only else True)
        except Exception:
            if local_files_only:
                raise
            resolved = resolve_jina_model_dir(model_dir=model_dir, local_files_only=False)

        self.model_dir = resolved
        self.max_length = int(max_length)

        self.tokenizer = Tokenizer.from_file(str(resolved / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        pad_id = self.tokenizer.token_to_id("<pad>")
        self.tokenizer.enable_padding(pad_id=int(pad_id) if pad_id is not None else 0, pad_token="<pad>")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        threads = num_threads if num_threads is not None else min(8, max(2, os.cpu_count() or 4))
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(resolved / "model_quantized.onnx"),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self.session.get_inputs()}
        self._output_names = [o.name for o in self.session.get_outputs()]
        self._se_idx = self._output_names.index("sentence_embedding") if "sentence_embedding" in self._output_names else None

    def encode(
        self,
        texts: Sequence[str],
        normalize_embeddings: bool = True,
        batch_size: int = 16,
    ) -> np.ndarray:
        """SentenceTransformer.encode ile uyumlu deterministik CPU çıkarımı."""
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        prefixed = [_normalize_prefix(str(t)) for t in texts]
        chunks: list[np.ndarray] = []
        bs = max(1, int(batch_size))

        for start in range(0, len(prefixed), bs):
            batch = prefixed[start : start + bs]
            encs = self.tokenizer.encode_batch(batch)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)

            outputs = self.session.run(None, feed)
            if self._se_idx is not None:
                vecs = outputs[self._se_idx]
            else:
                lhs = outputs[0]
                last_pos = np.maximum(mask.sum(axis=1) - 1, 0)
                vecs = lhs[np.arange(lhs.shape[0]), last_pos, :]

            vecs = np.asarray(vecs, dtype=np.float32)
            if normalize_embeddings:
                vecs = _l2_normalize(vecs)
            chunks.append(vecs)

        return np.vstack(chunks)
