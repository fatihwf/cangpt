# CanGPT Sayısal Skor Tablosu (%75 Embedding + %25 BM25)

- **Referans Korpus:** 158 adet insan onaylı gerçek CanGPT cevabı (`temiz-data.jsonl`)
- **Embedding Modeli (%75 ağırlık):** `intfloat/multilingual-e5-small` (0.5 × merkez kosinüs + 0.5 × en yakın 5 gerçek CanGPT kosinüsü)
- **Lexical Skor (%25 ağırlık):** Türkçe stopword temizlikli Okapi **BM25** (en yakın 5 gerçek CanGPT ortalaması)
- **Kalibrasyon:** Gerçek CanGPT'nin kendi iç tutarlılığı (Leave-One-Out) = **`100.0`** (`raw_emb=0.9259`, `raw_bm25=3.338`).

## Referans

| Sıra | Yöntem / Model | **CanGPT Skoru** ↑ | Embedding (%75) | BM25 (%25) | Ham Kosinüs | Ham BM25 | Soru |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **Gerçek CanGPT (Tavan — 158 gerçek cevap LOO)** | **100.0** | 100.0 | 100.0 | `0.9259` | `3.34` | 158 |
| 2 | **Soğuk Gemma 4 (Sıfır Sistem Promptu Tabanı)** | **79.3** | 87.3 | 55.3 | `0.8997` | `1.85` | 146 |

## Faz 3 (Sabit 8 Soru)

| Sıra | Yöntem / Model | **CanGPT Skoru** ↑ | Embedding (%75) | BM25 (%25) | İkonik (4) | Görülmemiş (4) | Ham Kosinüs | Ham BM25 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **v7 G4-MeroMero 26B-A4B + Soğuk Zıtlık Pusulası (L10-20, s=+2.2)** | **90.6** | 96.5 | 72.9 | 92.9 | 88.2 | `0.9186` | `2.43` |
| 2 | **26B-A4B MoE G4-MeroMero (Ollama IQ4_XS)** | **89.1** | 97.1 | 65.1 | 91.6 | 86.5 | `0.9199` | `2.17` |
| 3 | **v0 Ham Gemma 4 12B (Ollama)** | **89.0** | 96.3 | 66.9 | 91.4 | 86.5 | `0.9183` | `2.23` |
| 4 | **v6 G4-MeroMero 26B-A4B + Sabit Zirve Pusulası (L10-20, s=+0.8)** | **89.0** | 96.8 | 65.7 | 91.6 | 86.5 | `0.9193` | `2.19` |
| 5 | **v6 G4-MeroMero 26B-A4B + Sabit Zirve Pusulası (L10-20, s=+1.5)** | **88.2** | 96.5 | 63.5 | 91.1 | 85.3 | `0.9186` | `2.12` |
| 6 | **v7 G4-MeroMero 26B-A4B + Soğuk Zıtlık Pusulası (L10-20, s=+1.0)** | **88.2** | 95.0 | 67.8 | 89.9 | 86.5 | `0.9157` | `2.26` |
| 7 | **v7 G4-MeroMero 26B-A4B + Soğuk Zıtlık Pusulası (L10-20, s=+1.5)** | **88.1** | 95.3 | 66.3 | 90.1 | 86.0 | `0.9163` | `2.21` |
| 8 | **v6 G4-MeroMero 26B-A4B Ham (llama.cpp s=0.0)** | **87.9** | 95.6 | 64.8 | 92.4 | 83.4 | `0.9169` | `2.16` |
| 9 | **v7 G4-MeroMero 26B-A4B + Soğuk Zıtlık Pusulası (L10-20, s=+0.6)** | **87.4** | 94.1 | 67.3 | 91.3 | 83.5 | `0.9137` | `2.25` |
| 10 | **v4 Saf Zirve Vektörü 12B (conv 6-15) (alpha=+0.4)** | **86.9** | 95.5 | 61.3 | 88.8 | 85.1 | `0.9166` | `2.05` |
| 11 | **v1 SFT (adamw_torch, lr=8e-5, 3 ep)** | **86.3** | 95.4 | 59.0 | 87.7 | 84.9 | `0.9165` | `1.97` |
| 12 | **v5 Karakter Çekirdek + Kaydırma 12B (Sabit Boy a=+0.4, ±18° Oracle)** | **86.2** | 95.6 | 58.2 | 89.1 | 83.3 | `0.9167` | `1.94` |
| 13 | **v5 Karakter Çekirdek + Kaydırma 12B (a=+0.4, b=+0.35)** | **86.1** | 94.2 | 61.7 | 88.0 | 84.2 | `0.9140` | `2.06` |
| 14 | **v2 DPO-A Soğuk/Bağlamsız (Senin Hipotezin)** | **86.0** | 94.2 | 61.5 | 87.8 | 84.3 | `0.9140` | `2.05` |
| 15 | **v3 Kişilik Vektörü 12B (alpha=+0.3)** | **86.0** | 93.3 | 64.0 | 88.2 | 83.8 | `0.9121` | `2.14` |
| 16 | **FINAL cangpt:12b (Ollama Q4_K_M)** | **85.8** | 95.3 | 57.4 | 87.5 | 84.2 | `0.9163` | `1.91` |
| 17 | **v4 Saf Zirve Vektörü 12B (conv 6-15) (alpha=+0.2)** | **85.8** | 94.7 | 59.1 | 88.8 | 82.9 | `0.9151` | `1.97` |
| 18 | **v4 Saf Zirve Vektörü 12B (conv 6-15) (alpha=+0.6)** | **85.8** | 94.2 | 60.6 | 88.7 | 82.9 | `0.9140` | `2.02` |
| 19 | **v2 DPO-B Bağlamlı/On-Policy (Hard Negatives)** | **85.7** | 95.2 | 57.1 | 86.7 | 84.7 | `0.9161` | `1.91` |
| 20 | **v5 Karakter Çekirdek + Kaydırma 12B (a=+0.4, b=+0.70)** | **85.6** | 94.5 | 58.7 | 88.6 | 82.5 | `0.9146` | `1.96` |
| 21 | **v0 Ham Gemma 4 12B (4-bit)** | **85.3** | 93.2 | 61.7 | 87.8 | 82.8 | `0.9118` | `2.06` |
| 22 | **v5 Karakter Çekirdek + Kaydırma 12B (Sabit Boy a=+0.4, ±10° Oracle)** | **84.7** | 93.0 | 59.5 | 86.1 | 83.2 | `0.9115` | `1.99` |
| 23 | **27B Dense Hemmingway-1 (Ollama IQ4_XS)** | **84.1** | 92.0 | 60.2 | 87.8 | 80.3 | `0.9095` | `2.01` |
| 24 | **v3 Kişilik Vektörü 12B (alpha=+0.6)** | **82.7** | 90.8 | 58.1 | 84.6 | 80.7 | `0.9070` | `1.94` |
| 25 | **v6 G4-MeroMero 26B-A4B + Sabit Zirve Pusulası (L10-20, s=+2.5)** | **82.1** | 91.4 | 54.1 | 81.8 | 82.4 | `0.9082` | `1.81` |
| 26 | **v3 Kişilik Vektörü 12B (alpha=+1.0)** | **80.4** | 86.1 | 63.1 | 87.1 | 73.7 | `0.8973` | `2.10` |

## Faz 2 (4 İkonik Soru)

| Sıra | Yöntem / Model | **CanGPT Skoru** ↑ | Embedding (%75) | BM25 (%25) | Ham Kosinüs | Ham BM25 | Soru |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **Gemma 4 12B (Q4_K_M)** | **91.4** | 98.0 | 71.4 | `0.9219` | `2.38` | 4 |
| 2 | **Qwen 3 14B (Q4_K_M)** | **88.0** | 95.2 | 66.2 | `0.9160` | `2.21` | 4 |
| 3 | **Qwen 3.5 9B (Q4_K_M)** | **87.6** | 94.2 | 67.9 | `0.9139` | `2.27` | 4 |

## Faz 4 (26B-27B Sade Prompt, 5 Soru)

| Sıra | Yöntem / Model | **CanGPT Skoru** ↑ | Embedding (%75) | BM25 (%25) | Ham Kosinüs | Ham BM25 | Soru |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **26B-A4B MoE (G4-MeroMero IQ4_XS)** | **82.6** | 93.1 | 51.4 | `0.9116` | `1.71` | 5 |
| 2 | **12B Mevcut (cangpt:12b — sade prompt)** | **81.2** | 91.3 | 50.9 | `0.9080` | `1.70` | 5 |
| 3 | **27B Dense (Hemmingway-1 IQ4_XS)** | **76.4** | 85.9 | 47.8 | `0.8969` | `1.59` | 5 |

## Activation Steering (Gemma 4 12B, 8 Soru)

| Sıra | Yöntem / Model | **CanGPT Skoru** ↑ | Embedding (%75) | BM25 (%25) | Ham Kosinüs | Ham BM25 | Soru |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **`alpha = +0.30`** | **86.0** | 93.3 | 64.0 | `0.9121` | `2.14` | 8 |
| 2 | **`alpha = +0.60`** | **82.7** | 90.8 | 58.1 | `0.9070` | `1.94` | 8 |
| 3 | **`alpha = +1.00`** | **80.4** | 86.1 | 63.1 | `0.8973` | `2.10` | 8 |
