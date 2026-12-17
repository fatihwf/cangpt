#!/usr/bin/env python3
"""18_score_models.py — CanGPT Benzerlik Skorlayıcısı (%75 Multilingual Embedding + %25 Türkçe BM25).

Gerçek CanGPT cevapları (`data/curated/sft_train_no_system.jsonl`, 158 gerçek cevap)
referans korpus alınarak şu ana kadarki tüm modelleri ve eğitim yöntemlerini tek bir
sayısal liderlik tablosunda (`reports/cangpt_scoreboard.md`) kıyaslar.

Tamamen CPU üzerinde çalışır (GPU VRAM'e dokunmaz).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = PROJECT_ROOT / "data" / "curated" / "sft_train_no_system.jsonl"
DPO_COLD_PATH = PROJECT_ROOT / "data" / "training" / "dpo_cold.jsonl"
EVAL_RUNS_DIR = PROJECT_ROOT / "reports" / "eval_runs"
BAKEOFF_12B_MD = PROJECT_ROOT / "reports" / "model_bakeoff_report.md"
BAKEOFF_27B_MD = PROJECT_ROOT / "reports" / "bakeoff_27b_natural_report.md"
STEERING_MD = PROJECT_ROOT / "reports" / "persona_steering_gemma4_12b.md"
SCOREBOARD_MD = PROJECT_ROOT / "reports" / "cangpt_scoreboard.md"
SCOREBOARD_JSON = PROJECT_ROOT / "reports" / "cangpt_scoreboard.json"

EMBED_MODEL_ID = "intfloat/multilingual-e5-small"
EMB_WEIGHT = 0.75
BM25_WEIGHT = 0.25

TR_STOPWORDS = {
    "ve", "bir", "bu", "da", "de", "ile", "için", "ama", "fakat", "ancak", "ki", "mi", "mı",
    "mu", "mü", "ne", "o", "şu", "ben", "sen", "biz", "siz", "onlar", "ya", "veya", "gibi",
    "kadar", "daha", "en", "çok", "az", "her", "hiç", "şey", "var", "yok", "ol", "olan",
    "olarak", "diye", "ise", "eğer", "çünkü", "hem", "ne", "nasıl", "neden", "niye", "kim",
    "benim", "senin", "onun", "bizim", "sizin", "bana", "sana", "ona", "beni", "seni", "onu",
    "bunu", "şunu", "böyle", "şöyle", "öyle", "şimdi", "sonra", "önce", "burada", "orada",
}


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def tokenize_tr(text: str) -> list[str]:
    clean = re.sub(r"[^\wçğıöşüÇĞİÖŞÜ]+", " ", tr_lower(text))
    toks = [w for w in clean.split() if len(w) >= 2 and w not in TR_STOPWORDS]
    return toks


class TurkishBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokenized = [tokenize_tr(d) for d in docs]
        self.N = len(self.tokenized)
        self.doc_lens = [len(t) for t in self.tokenized]
        self.avgdl = sum(self.doc_lens) / max(self.N, 1)
        self.tfs = [Counter(t) for t in self.tokenized]
        df: Counter[str] = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_toks = tokenize_tr(query)
        if not q_toks:
            return [0.0] * self.N
        # Tekrarlayan sorgu kelimelerini de ağırlıkla say (uzunluk etkisini dengelemek için normalize)
        q_unique = list(dict.fromkeys(q_toks))
        scores: list[float] = []
        for idx in range(self.N):
            dl = self.doc_lens[idx]
            tf = self.tfs[idx]
            s = 0.0
            for term in q_unique:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1.0)))
                s += idf * (f * (self.k1 + 1.0)) / denom
            # Sorgu uzunluğuna göre normalize (uzun cevapların sırf kelime fazlalığıyla hile yapmasını önler)
            scores.append(s / math.sqrt(max(len(q_unique), 1)))
        return scores

    def topk_mean(self, query: str, k: int = 5, exclude_idx: int | None = None) -> float:
        sc = self.score_all(query)
        if exclude_idx is not None and 0 <= exclude_idx < len(sc):
            sc[exclude_idx] = -1.0
        top = sorted(sc, reverse=True)[:k]
        return sum(max(x, 0.0) for x in top) / max(len(top), 1)


class E5Embedder:
    def __init__(self, model_id: str = EMBED_MODEL_ID) -> None:
        print(f"[EMBED] Yükleniyor (CPU): {model_id}", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        self.model.eval()

    def encode(self, texts: list[str], batch_size: int = 16) -> torch.Tensor:
        all_embs: list[torch.Tensor] = []
        prefixed = [f"passage: {t.strip()}" for t in texts]
        with torch.inference_mode():
            for i in range(0, len(prefixed), batch_size):
                batch = prefixed[i : i + batch_size]
                enc = self.tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                out = self.model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                normed = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                all_embs.append(normed.cpu())
        return torch.cat(all_embs, dim=0)


def parse_markdown_bakeoff(md_path: Path) -> dict[str, list[str]]:
    """Markdown raporundan model bazlı cevap listelerini çıkarır."""
    if not md_path.exists():
        return {}
    text = md_path.read_text(encoding="utf-8")
    sections = re.split(r"\n---\n", text)
    by_model: dict[str, list[str]] = {}
    for sec in sections:
        if not re.search(r"^##\s+\d+\.", sec.strip(), flags=re.M):
            continue
        blocks = re.split(r"\n###\s+", sec)
        for blk in blocks[1:]:
            lines = blk.splitlines()
            if not lines:
                continue
            header = lines[0].strip()
            # Parantez içi hız/kelime bilgisini temizle -> temiz model adı
            m_name = re.sub(r"\s*\(`[^)]+`(?:,\s*`[^)]+`)?\)\s*$", "", header).strip()
            body = "\n".join(lines[1:]).strip()
            if body:
                by_model.setdefault(m_name, []).append(body)
    return by_model


def load_gold_cangpt_responses() -> list[str]:
    res: list[str] = []
    for line in GOLD_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        for m in obj["messages"]:
            if m["role"] == "assistant" and len(m["content"].split()) >= 6:
                res.append(m["content"].strip())
    return res


def load_cold_gemma_responses() -> list[str]:
    if not DPO_COLD_PATH.exists():
        return []
    res: list[str] = []
    for line in DPO_COLD_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        txt = obj["rejected"].replace("<turn|>", "").strip()
        if txt:
            res.append(txt)
    return res


def score_responses(
    responses: list[str],
    embedder: E5Embedder,
    bm25: TurkishBM25,
    gold_embs: torch.Tensor,
    gold_centroid: torch.Tensor,
    emb_floor: float,
    emb_ceil: float,
    bm25_ceil: float,
    leave_one_out: bool = False,
) -> dict[str, float]:
    if not responses:
        return {}
    embs = gold_embs if leave_one_out else embedder.encode(responses)
    sims_mat = torch.matmul(embs, gold_embs.T)  # [M, N]
    cent_sims = torch.matmul(embs, gold_centroid)  # [M]

    emb_raw_list: list[float] = []
    bm25_raw_list: list[float] = []

    for i, resp in enumerate(responses):
        row = sims_mat[i].clone()
        if leave_one_out:
            row[i] = -1.0
        top5_cos = float(torch.topk(row, k=min(5, len(row))).values.mean().item())
        c_sim = float(cent_sims[i].item())
        emb_raw = 0.5 * c_sim + 0.5 * top5_cos
        emb_raw_list.append(emb_raw)

        b_raw = bm25.topk_mean(resp, k=5, exclude_idx=i if leave_one_out else None)
        bm25_raw_list.append(b_raw)

    avg_emb_raw = sum(emb_raw_list) / len(emb_raw_list)
    avg_bm25_raw = sum(bm25_raw_list) / len(bm25_raw_list)

    # 0-100 kalibreli skorlar (emb_floor = ilgisiz taban, emb_ceil/bm25_ceil = gerçek CanGPT tavanı)
    emb_100 = 100.0 * max(0.0, min(1.05, (avg_emb_raw - emb_floor) / max(emb_ceil - emb_floor, 1e-6)))
    bm25_100 = 100.0 * max(0.0, min(1.05, avg_bm25_raw / max(bm25_ceil, 1e-6)))
    total = EMB_WEIGHT * emb_100 + BM25_WEIGHT * bm25_100

    return {
        "total_score": round(total, 1),
        "emb_score": round(emb_100, 1),
        "bm25_score": round(bm25_100, 1),
        "raw_emb_cos": round(avg_emb_raw, 4),
        "raw_bm25": round(avg_bm25_raw, 3),
        "n_responses": len(responses),
    }


def main() -> int:
    gold_responses = load_gold_cangpt_responses()
    print(f"[KORPUS] Gerçek CanGPT referans sayısı: {len(gold_responses)} cevap", flush=True)

    embedder = E5Embedder()
    bm25 = TurkishBM25(gold_responses)
    gold_embs = embedder.encode(gold_responses)
    gold_centroid = torch.nn.functional.normalize(gold_embs.mean(dim=0), p=2, dim=0)

    # Kalibrasyon 1: Gerçek CanGPT Leave-One-Out tavanı
    sims_gold = torch.matmul(gold_embs, gold_embs.T)
    cent_gold = torch.matmul(gold_embs, gold_centroid)
    loo_embs: list[float] = []
    loo_bm25s: list[float] = []
    for i, r in enumerate(gold_responses):
        row = sims_gold[i].clone()
        row[i] = -1.0
        loo_embs.append(0.5 * float(cent_gold[i].item()) + 0.5 * float(torch.topk(row, k=5).values.mean().item()))
        loo_bm25s.append(bm25.topk_mean(r, k=5, exclude_idx=i))
    emb_ceil = sum(loo_embs) / len(loo_embs)
    bm25_ceil = sum(loo_bm25s) / len(loo_bm25s)
    emb_floor = 0.72  # E5 multilingual modelinde ilgisiz/düz Türkçe metin taban çizgisi

    print(f"[KALİBRASYON] Gerçek CanGPT LOO Tavanı -> raw_emb={emb_ceil:.4f} | raw_bm25={bm25_ceil:.3f}", flush=True)

    entries: list[dict[str, Any]] = []

    # 1. Referanslar
    real_sc = score_responses(gold_responses, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil, leave_one_out=True)
    entries.append({"group": "Referans", "name": "Gerçek CanGPT (Tavan — 158 gerçek cevap LOO)", **real_sc})

    cold_resps = load_cold_gemma_responses()
    if cold_resps:
        cold_sc = score_responses(cold_resps, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil)
        entries.append({"group": "Referans", "name": "Soğuk Gemma 4 (Sıfır Sistem Promptu Tabanı)", **cold_sc})

    # 2. Faz 3 Sabit 8-Prompt Koşuları (eval_runs/*.json)
    for jf in sorted(EVAL_RUNS_DIR.glob("*.json")):
        obj = json.loads(jf.read_text(encoding="utf-8"))
        all_r = [o["response"] for o in obj["outputs"]]
        iconic_r = [o["response"] for o in obj["outputs"] if o.get("group") == "İkonik"]
        unseen_r = [o["response"] for o in obj["outputs"] if o.get("group") == "Görülmemiş"]
        sc_all = score_responses(all_r, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil)
        sc_ico = score_responses(iconic_r, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil)
        sc_uns = score_responses(unseen_r, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil)
        entries.append(
            {
                "group": "Faz 3 (Sabit 8 Soru)",
                "name": obj["label"],
                "iconic_score": sc_ico.get("total_score"),
                "unseen_score": sc_uns.get("total_score"),
                **sc_all,
            }
        )

    # 3. Faz 2 Taban Model Seçmeleri (4 ikonik soru)
    for m_name, resps in parse_markdown_bakeoff(BAKEOFF_12B_MD).items():
        sc = score_responses(resps, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil)
        entries.append({"group": "Faz 2 (4 İkonik Soru)", "name": m_name, **sc})

    # 4. Faz 4: 26B-27B Doğal Test (varsa)
    for m_name, resps in parse_markdown_bakeoff(BAKEOFF_27B_MD).items():
        sc = score_responses(resps, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil)
        entries.append({"group": "Faz 4 (26B-27B Sade Prompt, 5 Soru)", "name": m_name, **sc})

    # 5. Kişilik Vektörü Yönlendirmesi (varsa)
    for m_name, resps in parse_markdown_bakeoff(STEERING_MD).items():
        sc = score_responses(resps, embedder, bm25, gold_embs, gold_centroid, emb_floor, emb_ceil, bm25_ceil)
        entries.append({"group": "Activation Steering (Gemma 4 12B, 8 Soru)", "name": m_name, **sc})

    # Markdown Raporu Yaz
    lines = [
        "# CanGPT Sayısal Skor Tablosu (%75 Embedding + %25 BM25)",
        "",
        f"- **Referans Korpus:** {len(gold_responses)} adet insan onaylı gerçek CanGPT cevabı (`temiz-data.jsonl`)",
        f"- **Embedding Modeli (%75 ağırlık):** `{EMBED_MODEL_ID}` (0.5 × merkez kosinüs + 0.5 × en yakın 5 gerçek CanGPT kosinüsü)",
        "- **Lexical Skor (%25 ağırlık):** Türkçe stopword temizlikli Okapi **BM25** (en yakın 5 gerçek CanGPT ortalaması)",
        f"- **Kalibrasyon:** Gerçek CanGPT'nin kendi iç tutarlılığı (Leave-One-Out) = **`100.0`** (`raw_emb={emb_ceil:.4f}`, `raw_bm25={bm25_ceil:.3f}`).",
        "",
    ]

    groups_order = [
        "Referans",
        "Faz 3 (Sabit 8 Soru)",
        "Faz 2 (4 İkonik Soru)",
        "Faz 4 (26B-27B Sade Prompt, 5 Soru)",
        "Activation Steering (Gemma 4 12B, 8 Soru)",
    ]

    for grp in groups_order:
        grp_items = [e for e in entries if e["group"] == grp]
        if not grp_items:
            continue
        grp_items.sort(key=lambda x: x["total_score"], reverse=True)
        lines.append(f"## {grp}")
        lines.append("")
        if grp == "Faz 3 (Sabit 8 Soru)":
            lines.append("| Sıra | Yöntem / Model | **CanGPT Skoru** ↑ | Embedding (%75) | BM25 (%25) | İkonik (4) | Görülmemiş (4) | Ham Kosinüs | Ham BM25 |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
            for idx, e in enumerate(grp_items, 1):
                lines.append(
                    f"| {idx} | **{e['name']}** | **{e['total_score']:.1f}** | {e['emb_score']:.1f} | {e['bm25_score']:.1f} | "
                    f"{e.get('iconic_score', '-')} | {e.get('unseen_score', '-')} | `{e['raw_emb_cos']:.4f}` | `{e['raw_bm25']:.2f}` |"
                )
        else:
            lines.append("| Sıra | Yöntem / Model | **CanGPT Skoru** ↑ | Embedding (%75) | BM25 (%25) | Ham Kosinüs | Ham BM25 | Soru |")
            lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
            for idx, e in enumerate(grp_items, 1):
                lines.append(
                    f"| {idx} | **{e['name']}** | **{e['total_score']:.1f}** | {e['emb_score']:.1f} | {e['bm25_score']:.1f} | "
                    f"`{e['raw_emb_cos']:.4f}` | `{e['raw_bm25']:.2f}` | {e['n_responses']} |"
                )
        lines.append("")

    SCOREBOARD_MD.parent.mkdir(parents=True, exist_ok=True)
    SCOREBOARD_MD.write_text("\n".join(lines), encoding="utf-8")
    SCOREBOARD_JSON.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[TAMAMLANDI] Skor tablosu -> {SCOREBOARD_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
