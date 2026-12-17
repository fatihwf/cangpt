#!/usr/bin/env python3
"""19_analyze_persona_geometry.py — CanGPT kişilik uzayının gerçek geometrik analizi (Gemma 4 12B Katman 24).

Tahmin yok, tamamen ölçüm:
  1. Tüm 146 tur (ve saf zirve conv 6-15 = 96 tur) için Gemma 4 12B Katman 24 fark vektörlerini çıkarır:
         d_i = h_24(CanGPT_i) - h_24(HamGemma_i)
  2. Ortak Çekirdek Zemin (basis vektör u_core = normalize(mean(d))) ve bunun toplam enerjideki payını ölçer.
  3. Gram-Schmidt ile u_core'u çıkarıp ortogonal artıkları bulur:
         r_i = d_i - (d_i · u_core) * u_core
  4. Artıklar üzerinde PCA varyans spektrumu + k=2..8 Küresel (Kosinüs) K-Means Silhouette analizi
     çalıştırarak optimal küme sayısını (k*) matematiksel olarak bulur.
  5. İnteraktif görselleştirme için tüm koordinatları ve örnek metinleri JSON olarak kaydeder.
"""

from __future__ import annotations

import unsloth  # noqa: F401

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from unsloth import FastModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "training" / "dpo_context.jsonl"
VEC_CACHE = PROJECT_ROOT / "training_outputs" / "persona_vectors" / "layer24_all_diffs.pt"
OUT_JSON = PROJECT_ROOT / "reports" / "persona_geometry_data.json"
MODEL_ID = "unsloth/gemma-4-12b-it"
TARGET_LAYER = 24


def extract_all_layer24(rows: list[dict[str, Any]]) -> torch.Tensor:
    if VEC_CACHE.exists():
        saved = torch.load(VEC_CACHE, weights_only=True)
        if saved.shape[0] == len(rows):
            print(f"[CACHE] Katman {TARGET_LAYER} vektörleri önbellekten yüklendi: {tuple(saved.shape)}", flush=True)
            return saved

    print(f"[GPU] Model yükleniyor: {MODEL_ID} (VRAM-güvenli, Katman {TARGET_LAYER})", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastModel.for_inference(model)
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    layer_mod = model.model.language_model.layers[TARGET_LAYER]

    captured: list[torch.Tensor] = []
    cur_p_len = [0]

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0, cur_p_len[0]:, :].detach().float().mean(dim=0).cpu())

    handle = layer_mod.register_forward_hook(_hook)
    diffs: list[torch.Tensor] = []
    t0 = time.time()

    try:
        for idx, r in enumerate(rows, start=1):
            p_ids = tok.encode(r["prompt"], add_special_tokens=False)
            c_ids = tok.encode(r["chosen"], add_special_tokens=False)
            j_ids = tok.encode(r["rejected"], add_special_tokens=False)
            if len(p_ids) > 850:
                p_ids = p_ids[:120] + p_ids[-730:]
            p_len = len(p_ids)
            cur_p_len[0] = p_len
            max_resp = max(16, 1150 - p_len)
            c_ids = c_ids[:max_resp]
            j_ids = j_ids[:max_resp]

            captured.clear()
            inp_c = torch.tensor([p_ids + c_ids], device=model.device)
            with torch.inference_mode():
                model(input_ids=inp_c, use_cache=False, logits_to_keep=1)
            hc = captured[0]
            del inp_c

            captured.clear()
            inp_j = torch.tensor([p_ids + j_ids], device=model.device)
            with torch.inference_mode():
                model(input_ids=inp_j, use_cache=False, logits_to_keep=1)
            hj = captured[0]
            del inp_j

            diffs.append(hc - hj)
            if idx % 25 == 0 or idx == len(rows):
                torch.cuda.empty_cache()
                print(f"  [KATMAN {TARGET_LAYER}] {idx}/{len(rows)} tur çıkarıldı ({time.time() - t0:.1f}s)", flush=True)
    finally:
        handle.remove()
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mat = torch.stack(diffs, dim=0)
    VEC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mat, VEC_CACHE)
    print(f"[KAYDEDİLDİ] {VEC_CACHE} -> {tuple(mat.shape)}", flush=True)
    return mat


def analyze_subset(name: str, D: np.ndarray, meta_rows: list[dict[str, Any]]) -> dict[str, Any]:
    N, dim = D.shape
    # 1. Çekirdek zemin (basis vektör) u_core
    mean_d = D.mean(axis=0)
    mean_norm = float(np.linalg.norm(mean_d))
    u_core = mean_d / (mean_norm + 1e-12)

    # Her vektörün u_core üzerindeki izdüşümü ve enerjisi
    proj_coeffs = D @ u_core  # [N]
    total_energy = float(np.sum(D ** 2))
    core_energy = float(np.sum(proj_coeffs ** 2))
    core_energy_pct = 100.0 * core_energy / max(total_energy, 1e-12)

    cos_to_core = proj_coeffs / (np.linalg.norm(D, axis=1) + 1e-12)

    # 2. Ortogonal artık (u_core çıkarıldıktan sonra kalan saf farklılıklar)
    R = D - np.outer(proj_coeffs, u_core)  # R ⊥ u_core
    R_norm = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)

    # 3. PCA spektrumu (artık uzayda kaç eksen gerçek sinyal taşıyor?)
    pca_full = PCA(n_components=min(15, N - 1), random_state=42)
    pca_full.fit(R)
    evr = [round(float(x) * 100.0, 2) for x in pca_full.explained_variance_ratio_]
    cum_evr = [round(float(x) * 100.0, 2) for x in np.cumsum(pca_full.explained_variance_ratio_)]

    # 4. Küresel K-Means (normalize edilmiş R_norm üzerinde -> kosinüs kümeleme) k=2..8
    k_results: list[dict[str, Any]] = []
    best_k = 2
    best_sil = -1.0
    best_labels = None
    best_centers = None

    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=30, random_state=42)
        labels = km.fit_predict(R_norm)
        sil = float(silhouette_score(R_norm, labels, metric="cosine"))
        sizes = [int(np.sum(labels == c)) for c in range(k)]
        k_results.append({"k": k, "silhouette_cosine": round(sil, 4), "cluster_sizes": sizes})
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels
            best_centers = km.cluster_centers_

    # 5. Görselleştirme için 2D koordinatlar (artık uzayın ilk 2 PCA bileşeni)
    coords_2d = PCA(n_components=2, random_state=42).fit_transform(R_norm)

    # Her kümenin en temsili (merkeze en yakın) 4 örneğini çıkar
    clusters_summary: list[dict[str, Any]] = []
    for c in range(best_k):
        idxs = np.where(best_labels == c)[0]
        center = best_centers[c]
        center_unit = center / (np.linalg.norm(center) + 1e-12)
        sims_to_c = R_norm[idxs] @ center_unit
        top_local = idxs[np.argsort(-sims_to_c)[:5]]
        conv_hist: dict[str, int] = {}
        for ii in idxs:
            cv = f"c{meta_rows[ii]['conv']:02d}"
            conv_hist[cv] = conv_hist.get(cv, 0) + 1
        clusters_summary.append(
            {
                "cluster_id": int(c),
                "size": int(len(idxs)),
                "mean_core_cos": round(float(cos_to_core[idxs].mean()), 3),
                "conv_distribution": dict(sorted(conv_hist.items())),
                "top_examples": [
                    {
                        "key": meta_rows[ii]["key"],
                        "conv": meta_rows[ii]["conv"],
                        "user": meta_rows[ii]["user"][:140],
                        "cangpt": meta_rows[ii]["cangpt"][:200],
                        "sim_to_center": round(float(R_norm[ii] @ center_unit), 3),
                    }
                    for ii in top_local
                ],
            }
        )

    points = [
        {
            "key": meta_rows[i]["key"],
            "conv": meta_rows[i]["conv"],
            "era": "Erken (Video 1)" if meta_rows[i]["conv"] < 6 else "Zirve (Video 2-5)",
            "cluster": int(best_labels[i]),
            "x": round(float(coords_2d[i, 0]), 4),
            "y": round(float(coords_2d[i, 1]), 4),
            "core_proj": round(float(proj_coeffs[i]), 3),
            "core_cos": round(float(cos_to_core[i]), 3),
            "user": meta_rows[i]["user"][:120],
            "cangpt": meta_rows[i]["cangpt"][:180],
        }
        for i in range(N)
    ]

    print(f"\n=== [{name}] (N={N}) ===", flush=True)
    print(f"  Çekirdek Zemin (u_core) Enerji Payı: %{core_energy_pct:.1f} | Ort. Kosinüs: {cos_to_core.mean():+.3f}", flush=True)
    print(f"  Artık PCA ilk 5 bileşen (%): {evr[:5]} (Kümülatif: {cum_evr[:5]})", flush=True)
    print(f"  Optimal Küme Sayısı: k* = {best_k} (Cosine Silhouette = {best_sil:.4f})", flush=True)
    for kr in k_results:
        print(f"    k={kr['k']}: silhouette={kr['silhouette_cosine']:.4f} | boyutlar={kr['cluster_sizes']}", flush=True)

    return {
        "name": name,
        "n_turns": N,
        "layer": TARGET_LAYER,
        "core_energy_pct": round(core_energy_pct, 2),
        "residual_energy_pct": round(100.0 - core_energy_pct, 2),
        "mean_core_cos": round(float(cos_to_core.mean()), 4),
        "pca_explained_pct": evr,
        "pca_cumulative_pct": cum_evr,
        "k_sweep": k_results,
        "best_k": best_k,
        "best_silhouette": round(best_sil, 4),
        "clusters": clusters_summary,
        "points": points,
    }


def extract_last_user(prompt_str: str) -> str:
    parts = prompt_str.split("<|turn>user\n")
    if len(parts) < 2:
        return ""
    return parts[-1].split("<turn|>")[0].strip()


def main() -> int:
    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    D_all = extract_all_layer24(rows).numpy()

    meta_all = [
        {
            "key": r["meta"]["key"],
            "conv": int(r["meta"]["key"].split("_")[0][1:]),
            "user": extract_last_user(r["prompt"]),
            "cangpt": r["chosen"].replace("<turn|>", "").strip(),
        }
        for r in rows
    ]

    peak_idxs = [i for i, m in enumerate(meta_all) if m["conv"] >= 6]
    D_peak = D_all[peak_idxs]
    meta_peak = [meta_all[i] for i in peak_idxs]

    res_all = analyze_subset("Tüm 5 Video (conv 0-15)", D_all, meta_all)
    res_peak = analyze_subset("Saf Zirve CanGPT (conv 6-15)", D_peak, meta_peak)

    payload = {"all_videos": res_all, "peak_only": res_peak}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[TAMAMLANDI] Geometri verisi -> {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
