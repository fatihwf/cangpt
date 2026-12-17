#!/usr/bin/env python3
"""17_persona_vector_steering.py — Gemma 4 12B üzerinde Kişilik Vektörü Yönlendirmesi (Activation Steering / CAA).

Mantık:
  1. Aynı prompta gerçek CanGPT cevabı (`chosen`) ve standart/ham Gemma 4 cevabı (`rejected`)
     verilirken modelin orta-geç katmanlarındaki (residual stream) ortalama aktivasyon farkı çıkarılır:
         v_persona[layer] = mean(h_chosen[layer] - h_rejected[layer])
  2. Ağırlıkları HİÇ değiştirmeden (sıfır ezber, sıfır zekâ kaybı!) çıkarım (inference) anında
     seçili katmanlara `+ alpha * v_persona[layer]` enjekte edilir.
  3. Aynı Gemma 4 12B modeli üzerinde `alpha = 0.0, 1.0, 2.0, 3.0` dozajları yan yana test edilip
     `reports/persona_steering_gemma4_12b.md` raporuna kaydedilir.
"""

from __future__ import annotations

import unsloth  # noqa: F401

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from unsloth import FastModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "training" / "dpo_context.jsonl"
DEFAULT_OUT_VEC = PROJECT_ROOT / "training_outputs" / "persona_vectors" / "gemma4_12b_context.pt"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "persona_steering_gemma4_12b.md"
DEFAULT_MODEL = "unsloth/gemma-4-12b-it"

SYSTEM_PROMPT_PATH = PROJECT_ROOT / "data" / "curated" / "system_prompt.md"
EVAL_RUNS_DIR = PROJECT_ROOT / "reports" / "eval_runs"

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


def get_decoder_layers(model: Any) -> Any:
    """Gemma4UnifiedForConditionalGeneration içindeki text decoder katman listesini bulur."""
    candidates = [
        lambda m: m.model.language_model.layers,
        lambda m: m.language_model.model.layers,
        lambda m: m.model.layers,
    ]
    for fn in candidates:
        try:
            layers = fn(model)
            if layers is not None and len(layers) > 0:
                return layers
        except AttributeError:
            continue
    raise RuntimeError("Decoder katmanları bulunamadı!")


def extract_persona_vectors(
    model: Any,
    tok: Any,
    layers: Any,
    rows: list[dict[str, Any]],
    target_layers: list[int],
    max_pairs: int = 80,
) -> dict[int, dict[str, Any]]:
    """Her hedef katman için chosen - rejected ortalama aktivasyon fark vektörünü çıkarır."""
    use_rows = rows[:max_pairs]
    diffs: dict[int, list[torch.Tensor]] = {l: [] for l in target_layers}
    resp_norms: dict[int, list[float]] = {l: [] for l in target_layers}

    captured: dict[int, torch.Tensor] = {}
    cur_p_len = [0]

    def make_hook(layer_idx: int):
        def _hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            # GPU belleğini şişirmemek için hemen sadece yanıt tokenlarının ortalamasını alıp CPU'ya taşı
            captured[layer_idx] = h[0, cur_p_len[0]:, :].detach().float().mean(dim=0).cpu()
        return _hook

    handles = [layers[l].register_forward_hook(make_hook(l)) for l in target_layers]

    t0 = time.time()
    try:
        for idx, r in enumerate(use_rows, start=1):
            p_ids = tok.encode(r["prompt"], add_special_tokens=False)
            c_ids = tok.encode(r["chosen"], add_special_tokens=False)
            j_ids = tok.encode(r["rejected"], add_special_tokens=False)

            # Prompt + yanıt toplamını 1150 token ile sınırla (16 GB VRAM'den ASLA taşmasın!)
            if len(p_ids) > 850:
                p_ids = p_ids[:120] + p_ids[-730:]
            p_len = len(p_ids)
            cur_p_len[0] = p_len
            max_resp = max(16, 1150 - p_len)
            c_ids = c_ids[:max_resp]
            j_ids = j_ids[:max_resp]

            # Chosen forward pass (logits_to_keep=1 -> dev 262K vocab logits tensörünü ayırmaz, ~1 GB VRAM tasarrufu!)
            captured.clear()
            inp_c = torch.tensor([p_ids + c_ids], device=model.device)
            with torch.inference_mode():
                model(input_ids=inp_c, use_cache=False, logits_to_keep=1)
            h_chosen = dict(captured)
            del inp_c

            # Rejected forward pass
            captured.clear()
            inp_j = torch.tensor([p_ids + j_ids], device=model.device)
            with torch.inference_mode():
                model(input_ids=inp_j, use_cache=False, logits_to_keep=1)
            h_rej = dict(captured)
            del inp_j

            for l in target_layers:
                diffs[l].append(h_chosen[l] - h_rej[l])
                resp_norms[l].append(float(h_chosen[l].norm().item()))

            if idx % 20 == 0 or idx == len(use_rows):
                torch.cuda.empty_cache()
                print(f"  [VEKTÖR ÇIKARIMI] {idx}/{len(use_rows)} çift işlendi ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()
        torch.cuda.empty_cache()

    result: dict[int, dict[str, Any]] = {}
    print("\n[KATMAN TUTARLILIK ANALİZİ (Kosinüs Uyumu — yüksek = daha net kişilik yönü)]", flush=True)
    for l in target_layers:
        mat = torch.stack(diffs[l], dim=0)  # [N, D]
        mean_vec = mat.mean(dim=0)
        mean_norm = float(mean_vec.norm().item())
        unit_vec = mean_vec / (mean_norm + 1e-8)
        # Her çiftin fark vektörünün ortalama yönle kosinüs benzerliği (sinyal/gürültü ölçüsü)
        cos_sims = torch.nn.functional.cosine_similarity(mat, unit_vec.unsqueeze(0), dim=-1)
        consistency = float(cos_sims.mean().item())
        avg_h_norm = sum(resp_norms[l]) / max(len(resp_norms[l]), 1)
        result[l] = {
            "mean_vec": mean_vec,
            "unit_vec": unit_vec,
            "mean_norm": mean_norm,
            "avg_hidden_norm": avg_h_norm,
            "consistency": consistency,
        }
        print(
            f"  Katman {l:2d}: tutarlılık={consistency:+.3f} | fark_norm={mean_norm:6.2f} | gizli_norm={avg_h_norm:7.2f}",
            flush=True,
        )
    return result


def generate_with_steering(
    model: Any,
    tok: Any,
    layers: Any,
    vectors: dict[int, dict[str, Any]],
    steer_layers: list[int],
    alpha: float,
    system_prompt: str,
    prompt_text: str,
) -> tuple[str, float]:
    handles = []
    if alpha != 0.0:
        for l in steer_layers:
            vec = (vectors[l]["mean_vec"] * alpha).to(device=model.device, dtype=torch.bfloat16)

            def make_steer_hook(v: torch.Tensor):
                def _hook(_module, _inp, output):
                    if isinstance(output, tuple):
                        return (output[0] + v,) + output[1:]
                    return output + v
                return _hook

            handles.append(layers[l].register_forward_hook(make_steer_hook(vec)))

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
    parser = argparse.ArgumentParser(description="Gemma 4 12B Kişilik Vektörü Yönlendirme (Activation Steering) Deneyi")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--vec-out", type=Path, default=DEFAULT_OUT_VEC)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-pairs", type=int, default=80)
    parser.add_argument("--min-conv", type=int, default=0, help="Sadece belirli sohbet indeksinden sonrasını al (örn: 6 = saf zirve CanGPT)")
    parser.add_argument("--run-prefix", default="v3_steer", help="eval_runs JSON dosya öneki")
    parser.add_argument("--label-prefix", default="v3 Kişilik Vektörü 12B", help="Skor tablosu etiketi")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.6, 1.0])
    args = parser.parse_args()

    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()

    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.min_conv > 0:
        rows = [r for r in rows if int(r["meta"]["key"].split("_")[0][1:]) >= args.min_conv]
    print(f"[STEERING] Model yükleniyor: {args.model} | Veri: {args.data.name} (min_conv={args.min_conv} -> {len(rows)} çift)", flush=True)

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastModel.for_inference(model)
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    print(f"[STEERING] Toplam katman: {n_layers}", flush=True)

    # Orta-geç katmanları tara (Gemma 4 12B'de 48 katman -> 14..36 arası her 2. katman)
    scan_layers = list(range(int(n_layers * 0.30), int(n_layers * 0.78), 2))
    vectors = extract_persona_vectors(model, tok, layers, rows, scan_layers, max_pairs=args.max_pairs)

    args.vec_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vectors, args.vec_out)
    print(f"[KAYDEDİLDİ] Vektörler -> {args.vec_out}", flush=True)

    # En yüksek tutarlılığa sahip ilk 5 orta katmanı otomatik seç
    ranked = sorted(scan_layers, key=lambda l: vectors[l]["consistency"], reverse=True)
    steer_layers = sorted(ranked[:5])
    print(f"[SEÇİLEN YÖNLENDİRME KATMANLARI] {steer_layers}", flush=True)

    all_results: dict[float, list[dict[str, Any]]] = {}
    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for a_idx, alpha in enumerate(args.alphas, start=1):
        print(f"\n================ ALPHA = {alpha:+.2f} ================", flush=True)
        alpha_outs = []
        for p_id, p_grp, p_title, p_text in TEST_PROMPTS:
            ans, tps = generate_with_steering(model, tok, layers, vectors, steer_layers, alpha, system_prompt, p_text)
            alpha_outs.append({"id": p_id, "group": p_grp, "title": p_title, "prompt": p_text, "response": ans, "tps": round(tps, 1), "tokens": len(ans.split())})
            print(f"  [{p_title[:24]}] ({len(ans.split())} kel, {tps:.1f} tok/s) | {ans.replace(chr(10), ' ')[:90]}...", flush=True)
        all_results[alpha] = alpha_outs

        # Eşit şartlar skor tablosuna otomatik girmesi için reports/eval_runs/ altına da kaydet
        run_name = f"{args.run_prefix}_a{str(alpha).replace('.', '_')}"
        run_obj = {
            "name": run_name,
            "label": f"{args.label_prefix} (alpha={alpha:+.1f})",
            "order": 10 + a_idx,
            "backend": "unsloth-steering",
            "model": args.model,
            "adapter": None,
            "steer_layers": steer_layers,
            "alpha": alpha,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "outputs": alpha_outs,
        }
        (EVAL_RUNS_DIR / f"{run_name}.json").write_text(json.dumps(run_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Rapor yaz
    lines = [
        "# Gemma 4 12B — Kişilik Vektörü Yönlendirmesi (Activation Steering) Raporu",
        "",
        f"- **Model:** `{args.model}` (ağırlık eğitimi YOK, sıfır LoRA)",
        f"- **Vektör Kaynağı:** `{args.data.name}` ({min(len(rows), args.max_pairs)} zıt çift: gerçek CanGPT − ham Gemma 4)",
        f"- **Otomatik Seçilen En Tutarlı 5 Katman:** `{steer_layers}`",
        f"- **Test Edilen Dozajlar (`alpha`):** `{args.alphas}`",
        "",
        "## Katman Tutarlılık Özeti",
        "",
        "| Katman | Kosinüs Tutarlılığı | Fark Normu | Seçildi mi? |",
        "|---:|---:|---:|:---:|",
    ]
    for l in scan_layers:
        v = vectors[l]
        mark = "✅" if l in steer_layers else ""
        lines.append(f"| {l} | `{v['consistency']:+.3f}` | `{v['mean_norm']:.2f}` | {mark} |")

    for p_idx, (_, _, p_title, p_text) in enumerate(TEST_PROMPTS):
        lines.extend(["", "---", "", f"## {p_title}", "", f"> **Osman:** {p_text}", ""])
        for alpha in args.alphas:
            o = all_results[alpha][p_idx]
            lines.append(f"### `alpha = {alpha:+.2f}` (`{len(o['response'].split())} kelime`, `{o['tps']} tok/s`)")
            lines.append("")
            lines.append(o["response"])
            lines.append("")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[TAMAMLANDI] Rapor -> {args.report}", flush=True)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
