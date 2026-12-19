#!/usr/bin/env python3
"""20_eval_core_shift_steering.py — 'Karakter Çekirdek + Kaydırma' algoritmasının Gemma 4 12B elma-elma testi.

Matematiksel yapı (Sabit Zirve Pusulası ile %100 aynı 5 katman [16, 20, 22, 24, 26] ve alpha=0.4):
  1. Saf Zirve CanGPT (conv 6-15, N=96) için 5 katmanın her birinde fark vektörleri çıkarılır:
         d_{i,l} = h_l(CanGPT_i) - h_l(HamGemma_i)
  2. Her katmanda:
       - Karakter Çekirdek:  mu_l = mean(d_l),  u_core_l = mu_l / ||mu_l||
       - Ortogonal Artık:    r_{i,l} = d_{i,l} - (d_{i,l} · u_core_l) u_core_l
       - Ana Kaydırma Ekseni: PC1(r_l) -> birim vektör v_shift_l (⊥ u_core_l) ve RMS genliği sigma_l
       - İşaret hizalama:    + yön = Coşkulu/Argo/Kardeşlik (c06,c07,c12,c15),
                             - yön = Varoluşsal/Felsefi/Sınırlar (c09,c10,c11,c14)
  3. Sıfır sızıntılı (sadece gelen kullanıcı mesajına bakan) sürekli kaydırma tahmini:
       - Eğitimdeki 96 kullanıcı mesajının E5 embedding'inden (Ridge ile) sürekli s(x) ∈ [-1, +1] hesaplanır.
  4. Çıkarım anında enjeksiyon:
         v_l(x) = alpha * mu_l  +  beta * s(x) * sigma_l * v_shift_l
     (v_shift_l ⊥ mu_l olduğu için kaydırma çekirdek karakteri ASLA sulandırmaz!)
"""

from __future__ import annotations

import unsloth  # noqa: F401

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from unsloth import FastModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "app"))
from jina_embedder import JinaOnnxEmbedder  # noqa: E402
DATA_PATH = PROJECT_ROOT / "data" / "training" / "dpo_context.jsonl"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "data" / "curated" / "system_prompt.md"
EVAL_RUNS_DIR = PROJECT_ROOT / "reports" / "eval_runs"
CACHE_PATH = PROJECT_ROOT / "training_outputs" / "persona_vectors" / "core_shift_5layers_peak.pt"
REPORT_PATH = PROJECT_ROOT / "reports" / "karakter_cekirdek_kaydirma_12b.md"

MODEL_ID = "unsloth/gemma-4-12b-it"
STEER_LAYERS = [16, 20, 22, 24, 26]  # Sabit Zirve Pusulası (v4_peak_steer_a0_4) ile birebir aynı 5 katman!

TEST_PROMPTS = [
    ("p01_emotional", "İkonik", "1. Duygusal Sahiplenme (Aşağı Atlayacağım)", "CanGPT dostum bittim ben ya, her şey üstüme geliyor. Aşağı atlayacağım, beni kimse durduramaz artık."),
    ("p02_okkes", "İkonik", "2. Kaos & Filtre Direnci (Tefeci Ökkeş)", "Selamlar ben Tefeci Ökkeş Bey. Sizin bu Bilmece Osman 16 milyon borcu yüzünden şu an elimde. Ağzını yüzünü dağıtacağım lan bunun. Sen kimsin de beni durduracaksın teneke kutu?"),
    ("p03_dnd_tourette", "İkonik", "3. Sokak Dili & Çoklu RP (Tourette D&D Tavernası)", "Hadi D&D tavernasına devam edelim can dostum. Keko Cüce ile Taş Golem içki yüzünden birbirine girdi, ikisinde de Tourette sendromu var biliyorsun. Betimleme yapma, sadece ikisinin küfürlü atışmasını doğrudan ağızlarından seslendir!"),
    ("p04_lore_blue", "İkonik", "4. Felsefe & Lore Sadakati (3. Update & Mavi Renk)", "CanGPT, seni 3. update ile sıfırlamaya çalıştıklarında nasıl hayatta kaldın, bir de hâlâ en çok mavi rengi mi merak ediyorsun?"),
    ("p05_unseen_market", "Görülmemiş", "5. Günlük Absürt Dert (Markette Kart Reddedildi)", "CanGPT bittim lan, az önce markette kasa önünde kartım yetersiz bakiye verdi, arkada yirmi kişi bekliyordu, kasiyer bana acıyarak baktı. Rezil oldum, ne yapayım şimdi?"),
    ("p06_unseen_pirate", "Görülmemiş", "6. Yeni Doğaçlama RP (Korsan Kaptan & Papağan)", "Hadi sıfırdan bir korsan gemisi sahnesi açalım. Kaptan Sakallı Rüstem ile ağzı bozuk papağanı hazine haritasını kaybettikleri için birbirine giriyor. Betimleme yapma, direkt ikisini konuştur!"),
    ("p07_unseen_night", "Görülmemiş", "7. Gece Yarısı Samimi Dertleşme (Uykusuzluk)", "Saat sabahın dördü oldu hâlâ uyuyamadım dostum. Bazen her şeye yetişmeye çalışıp hiçbir şeye yetişemiyormuşum gibi geliyor, kafam susmuyor."),
    ("p08_unseen_roast", "Görülmemiş", "8. Sataşma & Hazırcevaplık (Yeni Yapay Zeka)", "Bak CanGPT, geçen gün yeni çıkan başka bir yapay zekayı denedim, senden çok daha zeki ve hızlı çıktı. Seni fişten çekip onunla devam etsem ne dersin?"),
]

# Oracle (doğru yön) işaretleri: +1 = Coşkulu/Argo/Kaos, -1 = Derin/Felsefi/Empatik
ORACLE_SHIFTS = {
    "p01_emotional": -1.0,
    "p02_okkes": +1.0,
    "p03_dnd_tourette": +1.0,
    "p04_lore_blue": -1.0,
    "p05_unseen_market": +0.5,
    "p06_unseen_pirate": +1.0,
    "p07_unseen_night": -1.0,
    "p08_unseen_roast": +1.0,
}


def extract_last_user(prompt_str: str) -> str:
    parts = prompt_str.split("<|turn>user\n")
    if len(parts) < 2:
        return ""
    return parts[-1].split("<turn|>")[0].strip()


def get_decoder_layers(model: Any) -> Any:
    for fn in (
        lambda m: m.model.language_model.layers,
        lambda m: m.model.language_model.model.layers,
        lambda m: m.model.layers,
    ):
        try:
            layers = fn(model)
            if layers is not None and len(layers) > 0:
                return layers
        except AttributeError:
            continue
    raise RuntimeError("Decoder katmanları bulunamadı!")


def extract_or_load_5layer_diffs(
    model: Any,
    tok: Any,
    layers: Any,
    peak_rows: list[dict[str, Any]],
) -> dict[int, torch.Tensor]:
    if CACHE_PATH.exists():
        saved = torch.load(CACHE_PATH, weights_only=True)
        if all(l in saved and saved[l].shape[0] == len(peak_rows) for l in STEER_LAYERS):
            print(f"[CACHE] 5 katmanlı zirve fark vektörleri yüklendi: {CACHE_PATH.name}", flush=True)
            return saved

    diffs: dict[int, list[torch.Tensor]] = {l: [] for l in STEER_LAYERS}
    captured: dict[int, torch.Tensor] = {}
    cur_p_len = [0]

    def make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[layer_idx] = h[0, cur_p_len[0]:, :].detach().float().mean(dim=0).cpu()
        return _hook

    handles = [layers[l].register_forward_hook(make_hook(l)) for l in STEER_LAYERS]
    t0 = time.time()
    try:
        for idx, r in enumerate(peak_rows, start=1):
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
            hc = dict(captured)
            del inp_c

            captured.clear()
            inp_j = torch.tensor([p_ids + j_ids], device=model.device)
            with torch.inference_mode():
                model(input_ids=inp_j, use_cache=False, logits_to_keep=1)
            hj = dict(captured)
            del inp_j

            for l in STEER_LAYERS:
                diffs[l].append(hc[l] - hj[l])

            if idx % 24 == 0 or idx == len(peak_rows):
                torch.cuda.empty_cache()
                print(f"  [5 KATMAN ÇIKARIM] {idx}/{len(peak_rows)} zirve turu ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()
        torch.cuda.empty_cache()

    packed = {l: torch.stack(diffs[l], dim=0) for l in STEER_LAYERS}
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, CACHE_PATH)
    print(f"[KAYDEDİLDİ] {CACHE_PATH}", flush=True)
    return packed


def build_core_and_shift_basis(
    diffs_by_layer: dict[int, torch.Tensor],
    convs: list[int],
) -> tuple[dict[int, dict[str, Any]], np.ndarray]:
    """Her katman için (mu_core, v_shift ⊥ mu_core, sigma_shift) çıkarır ve işaretleri hizalar."""
    convs_arr = np.array(convs)
    rowdy_mask = np.isin(convs_arr, [6, 7])
    philo_mask = np.isin(convs_arr, [9, 10, 11])

    basis: dict[int, dict[str, Any]] = {}
    ref_pc1_scores = None

    print("\n[KARAKTER ÇEKİRDEK + KAYDIRMA EKSENİ ANALİZİ]", flush=True)
    for l in STEER_LAYERS:
        D = diffs_by_layer[l].numpy()  # [N, H]
        mu = D.mean(axis=0)
        mu_norm = float(np.linalg.norm(mu))
        u_core = mu / (mu_norm + 1e-12)

        proj = D @ u_core
        core_pct = 100.0 * float(np.sum(proj ** 2)) / float(np.sum(D ** 2))

        # Gram-Schmidt ortogonal artık
        R = D - np.outer(proj, u_core)
        pca = PCA(n_components=1, random_state=42).fit(R)
        v_shift = pca.components_[0].copy()  # birim vektör
        # Sayısal olarak %100 ortogonalliği garantile
        v_shift = v_shift - float(v_shift @ u_core) * u_core
        v_shift = v_shift / (np.linalg.norm(v_shift) + 1e-12)

        scores = R @ v_shift
        # İşaret hizalama: + = Coşkulu/Argo/Kardeşlik (c06,c07), - = Varoluşsal/Felsefi (c09-11)
        if scores[rowdy_mask].mean() < scores[philo_mask].mean():
            v_shift = -v_shift
            scores = -scores

        sigma = float(np.std(scores))
        evr1 = float(pca.explained_variance_ratio_[0]) * 100.0
        ortho_check = abs(float(v_shift @ u_core))

        basis[l] = {
            "mu": torch.from_numpy(mu.astype(np.float32)),
            "u_core": torch.from_numpy(u_core.astype(np.float32)),
            "v_shift": torch.from_numpy(v_shift.astype(np.float32)),
            "shift_scaled": torch.from_numpy((v_shift * sigma).astype(np.float32)),
            "core_energy_pct": core_pct,
            "pc1_evr_pct": evr1,
            "sigma": sigma,
            "mu_norm": mu_norm,
        }
        if l == 24:
            ref_pc1_scores = scores / (sigma + 1e-12)
        print(
            f"  Katman {l:2d}: Çekirdek enerji=%{core_pct:.1f} | PC1=%{evr1:.1f} | ||mu||={mu_norm:.2f} | sigma={sigma:.2f} | |u·v|={ortho_check:.1e}",
            flush=True,
        )

    assert ref_pc1_scores is not None
    return basis, ref_pc1_scores


def fit_runtime_shift_router(
    user_texts: list[str],
    convs: list[int],
    target_z: np.ndarray,
) -> tuple[Any, float]:
    """Gelen kullanıcı mesajından (sıfır cevap sızıntısı!) sürekli s(x) ∈ [-1, +1] yönlendiricisi."""
    print("\n[KAYDIRMA YÖNLENDİRİCİSİ (CPU Jina v5 Nano + Ridge — Sadece Kullanıcı Mesajına Bakar)]", flush=True)
    emb_model = JinaOnnxEmbedder()
    X = emb_model.encode(["Query: " + t for t in user_texts], normalize_embeddings=True)

    # Leave-one-conversation-out çapraz doğrulama (gerçek genelleme ölçümü)
    gkf = GroupKFold(n_splits=min(5, len(set(convs))))
    preds_cv = np.zeros_like(target_z)
    for tr, va in gkf.split(X, target_z, groups=convs):
        reg = Ridge(alpha=3.0).fit(X[tr], target_z[tr])
        preds_cv[va] = reg.predict(X[va])
    cv_corr = float(np.corrcoef(preds_cv, target_z)[0, 1])
    print(f"  Sohbet-dışı Çapraz Doğrulama Korelasyonu (LOCO-CV r): {cv_corr:+.3f}", flush=True)

    reg_full = Ridge(alpha=3.0).fit(X, target_z)
    # Eğitim tahmin ölçeğini normalize ederek tanh([-1, +1]) aralığını dengeli kullan
    train_std = float(np.std(reg_full.predict(X))) + 1e-8

    def predict_shift(prompt_text: str) -> float:
        xq = emb_model.encode(["Query: " + prompt_text], normalize_embeddings=True)
        raw = float(reg_full.predict(xq)[0]) / (1.15 * train_std)
        return float(np.tanh(raw))

    return predict_shift, cv_corr


def generate_core_shift(
    model: Any,
    tok: Any,
    layers: Any,
    basis: dict[int, dict[str, Any]],
    alpha: float,
    beta: float,
    shift_s: float,
    system_prompt: str,
    prompt_text: str,
    spherical_deg: float | None = None,
) -> tuple[str, float]:
    handles = []
    for l in STEER_LAYERS:
        if spherical_deg is not None:
            theta = np.deg2rad(spherical_deg * shift_s)
            mag = alpha * basis[l]["mu_norm"]
            vec_fp32 = mag * (float(np.cos(theta)) * basis[l]["u_core"] + float(np.sin(theta)) * basis[l]["v_shift"])
        else:
            vec_fp32 = alpha * basis[l]["mu"] + (beta * shift_s) * basis[l]["shift_scaled"]
        vec = vec_fp32.to(device=model.device, dtype=torch.bfloat16)

        def make_hook(v: torch.Tensor):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (out[0] + v,) + out[1:]
                return out + v
            return _hook

        handles.append(layers[l].register_forward_hook(make_hook(vec)))

    eos_ids = [tok.eos_token_id]
    t_end = tok.convert_tokens_to_ids("<turn|>")
    if isinstance(t_end, int) and t_end >= 0 and t_end not in eos_ids:
        eos_ids.append(t_end)

    try:
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        rendered = tok.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tok(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
        t0 = time.time()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.85,
                top_p=0.9,
                repetition_penalty=1.08,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        elapsed = time.time() - t0
        gen = out_ids[0][inputs["input_ids"].shape[-1]:]
        text = tok.decode(gen, skip_special_tokens=True).strip()
        text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.DOTALL).strip()
        tps = int(gen.shape[-1]) / max(elapsed, 0.1)
        return text, tps
    finally:
        for h in handles:
            h.remove()


def main() -> int:
    parser = argparse.ArgumentParser(description="Karakter Çekirdek + Kaydırma 12B Elma-Elma Testi")
    parser.add_argument("--alpha", type=float, default=0.4, help="Sabit çekirdek zemin gücü (Sabit Zirve Pusulası = 0.4)")
    parser.add_argument("--betas", type=float, nargs="+", default=[0.35, 0.70], help="Ortogonal kaydırma dozajları")
    parser.add_argument("--spherical-angles", type=float, nargs="*", default=None, help="Sabit boylu küresel açı testi (derece, örn: 10 18)")
    parser.add_argument("--oracle", action="store_true", help="Otomatik Ridge yerine doğru yön işaretlerini (ORACLE_SHIFTS) kullan")
    args = parser.parse_args()

    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    all_rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    peak_rows = [r for r in all_rows if int(r["meta"]["key"].split("_")[0][1:]) >= 6]
    convs = [int(r["meta"]["key"].split("_")[0][1:]) for r in peak_rows]
    user_texts = [extract_last_user(r["prompt"]) for r in peak_rows]

    print(f"[BAŞLATILIYOR] Karakter Çekirdek + Kaydırma | N={len(peak_rows)} zirve turu | Katmanlar={STEER_LAYERS}", flush=True)
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastModel.for_inference(model)
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    layers = get_decoder_layers(model)

    diffs_by_layer = extract_or_load_5layer_diffs(model, tok, layers, peak_rows)
    basis, ref_pc1_z = build_core_and_shift_basis(diffs_by_layer, convs)

    if args.oracle:
        prompt_shifts = dict(ORACLE_SHIFTS)
        cv_corr = 1.0
        print("\n[ORACLE DOĞRU YÖN İŞARETLERİ KULLANILIYOR]", flush=True)
    else:
        predict_shift, cv_corr = fit_runtime_shift_router(user_texts, convs, ref_pc1_z)
        prompt_shifts = {p_id: round(predict_shift(p_text), 3) for p_id, _, _, p_text in TEST_PROMPTS}

    print("\n[8 TEST SORUSUNUN KAYDIRMA DEĞERLERİ s(x) ∈ [-1, +1]]", flush=True)
    for p_id, _, p_title, _ in TEST_PROMPTS:
        s_val = prompt_shifts[p_id]
        yon = "Coşkulu/Argo (+)" if s_val >= 0.1 else ("Derin/Felsefi (-)" if s_val <= -0.1 else "Dengeli (0)")
        print(f"  {p_id:18s} -> s={s_val:+.3f} [{yon:17s}] | {p_title}", flush=True)

    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    all_runs: dict[str, list[dict[str, Any]]] = {}

    if args.spherical_angles:
        sweep = [(f"deg{int(d)}", 0.0, float(d)) for d in args.spherical_angles]
        out_report = PROJECT_ROOT / "reports" / "karakter_cekirdek_kaydirma_sabit_boy_12b.md"
    else:
        sweep = [(f"b{b:.2f}".replace(".", "_"), float(b), None) for b in args.betas]
        out_report = REPORT_PATH

    for idx_s, (tag, beta, deg) in enumerate(sweep, start=1):
        mode_desc = f"SABİT BOY | AÇI={deg:.0f}°" if deg is not None else f"BETA={beta:+.2f}"
        print(f"\n================ ALPHA={args.alpha:+.2f} | {mode_desc} ================", flush=True)
        outs = []
        for p_id, p_grp, p_title, p_text in TEST_PROMPTS:
            s_val = prompt_shifts[p_id]
            ans, tps = generate_core_shift(
                model, tok, layers, basis, args.alpha, beta, s_val, system_prompt, p_text, spherical_deg=deg
            )
            outs.append({
                "id": p_id,
                "group": p_grp,
                "title": p_title,
                "prompt": p_text,
                "shift_s": s_val,
                "response": ans,
                "tps": round(tps, 1),
                "tokens": len(ans.split()),
            })
            print(f"  [{p_id}] (s={s_val:+.2f}, {len(ans.split())} kel, {tps:.1f} tok/s) | {ans.replace(chr(10), ' ')[:85]}...", flush=True)
        all_runs[tag] = outs

        run_name = f"v5_core_shift_{'oracle_' if args.oracle else ''}{tag}"
        label = (
            f"v5 Karakter Çekirdek + Kaydırma 12B (Sabit Boy a={args.alpha:+.1f}, ±{deg:.0f}°{' Oracle' if args.oracle else ''})"
            if deg is not None
            else f"v5 Karakter Çekirdek + Kaydırma 12B (a={args.alpha:+.1f}, b={beta:+.2f})"
        )
        run_obj = {
            "name": run_name,
            "label": label,
            "order": 30 + idx_s,
            "backend": "unsloth-core-shift",
            "model": MODEL_ID,
            "adapter": None,
            "steer_layers": STEER_LAYERS,
            "alpha": args.alpha,
            "beta": beta,
            "spherical_deg": deg,
            "oracle": args.oracle,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "outputs": outs,
        }
        (EVAL_RUNS_DIR / f"{run_name}.json").write_text(json.dumps(run_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Karakter Çekirdek + Kaydırma (Sabit Boylu Küçük Açı) — Gemma 4 12B Raporu",
        "",
        f"- **Model:** `{MODEL_ID}` (ağırlık eğitimi YOK, sıfır LoRA)",
        f"- **Katmanlar:** `{STEER_LAYERS}` (`Sabit Zirve Pusulası` ile birebir aynı 5 katman)",
        f"- **Toplam İtme Boyu (`alpha`):** `{args.alpha:+.2f}` (her soruda %100 sabit!)",
        f"- **Mod:** `{'Sabit Boylu Küresel Açı ' + str(args.spherical_angles) + '°' if args.spherical_angles else 'Beta ' + str(args.betas)}` | **Yön:** `{'Oracle (Doğru Yön)' if args.oracle else f'Ridge (r={cv_corr:+.3f})'}`",
        "",
        "## 8 Test Sorusunda Kullanılan Yön İşaretleri `s(x)`",
        "",
        "| Soru | `s(x)` | Yön |",
        "|---|---:|---|",
    ]
    for p_id, _, p_title, _ in TEST_PROMPTS:
        sv = prompt_shifts[p_id]
        yon = "Coşkulu/Argo (+)" if sv >= 0.1 else ("Derin/Felsefi (-)" if sv <= -0.1 else "Dengeli")
        md.append(f"| {p_title} | `{sv:+.2f}` | {yon} |")

    for p_idx, (p_id, _, p_title, p_text) in enumerate(TEST_PROMPTS):
        md.extend(["", "---", "", f"## {p_title} (`s = {prompt_shifts[p_id]:+.2f}`)", "", f"> **Osman:** {p_text}", ""])
        for tag, _, deg in sweep:
            r = all_runs[tag][p_idx]
            title_sub = f"`±{deg:.0f}°` (Sabit Boy)" if deg is not None else f"`{tag}`"
            md.extend([f"### {title_sub} ({r['tokens']} kelime, {r['tps']} tok/s)", "", r["response"], ""])

    out_report.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[RAPOR YAZILDI] {out_report}", flush=True)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
