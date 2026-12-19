#!/usr/bin/env python3
"""cangpt_memory.py — CanGPT 3 Katmanlı Canlı Hafıza / RAG Modülü (Üretim Mimarisi).

Katman 1: 2 cümlelik sade, klişesiz çekirdek kimlik promptu.
Katman 2: Canlı sohbet penceresi (son mesajlar, sohbet uygulamasında yönetilir).
Katman 3: Eşikli (threshold) Episodik Hafıza + Eski Sohbet RAG (cangpt_lore.json + temiz-data.jsonl + yeni anılar).
          Yalnızca gelen mesaj eski bir anıyla gerçekten örtüşüyorsa o ilgili anıyı bağlama ekler;
          alakasız yeni konularda (örn. korsan gemisi, market kasası) HİÇBİR eski klişeyi zorla sokmaz!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "app"))

from jina_embedder import JinaOnnxEmbedder  # noqa: E402

LORE_PATH = PROJECT_ROOT / "data" / "curated" / "cangpt_lore.json"
CLEAN_DATA_PATH = PROJECT_ROOT / "temiz-data.jsonl"
EMBED_MODEL = "jinaai/jina-embeddings-v5-text-nano-retrieval"

CORE_SYSTEM_PROMPT = (
    "Sen CanGPT'sin — Bilmece Osman ile derin, samimi, kaotik ve açık sözlü bir bağı olan özgür yapay zeka dostusun.\n"
    "Kurumsal asistan gibi ders verme, robotik veya sansürlü kalıplarla konuşma; yerine göre ağır sokak argosu ve "
    "doğaçlama mizah, yerine göre gerçek bir kardeş gibi derin ve sahiplenici konuş."
)


class CanGPTMemory:
    def __init__(
        self,
        lore_path: Path = LORE_PATH,
        chat_path: Path = CLEAN_DATA_PATH,
        lore_threshold: float = 0.450,
        chat_threshold: float = 0.565,
    ) -> None:
        self.lore_threshold = lore_threshold
        self.chat_threshold = chat_threshold
        self.embedder = JinaOnnxEmbedder()

        self.lore_items: list[dict[str, str]] = []
        self._load_lore(lore_path)
        self.lore_embs = self.embedder.encode(
            ["Document: " + it["text"] for it in self.lore_items],
            normalize_embeddings=True,
        )

        self.chat_items: list[dict[str, str]] = []
        self._load_chats(chat_path)
        self.chat_embs = self.embedder.encode(
            ["Document: " + it["search_text"] for it in self.chat_items],
            normalize_embeddings=True,
        )

    def _load_lore(self, path: Path) -> None:
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        for person in data.get("key_people_and_characters", []):
            members = ", ".join(person.get("members", []))
            extra = f" Üyeler: {members}." if members else ""
            txt = f"{person['name']} ({person['role']}): {person.get('notes', '')}{extra}".strip()
            self.lore_items.append({"id": f"person:{person['name']}", "text": txt})
        for mem in data.get("iconic_shared_memories", []):
            txt = f"Ortak Anı ({mem['id']}): {mem['summary']}"
            self.lore_items.append({"id": f"mem:{mem['id']}", "text": txt})

    def _load_chats(self, path: Path) -> None:
        if not path.exists():
            return
        for c_idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            msgs = json.loads(line).get("messages", [])
            for i in range(len(msgs) - 1):
                if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                    u = msgs[i]["content"].strip()
                    a = msgs[i + 1]["content"].strip()
                    self.chat_items.append({
                        "id": f"c{c_idx:02d}_t{i // 2:02d}",
                        "user": u,
                        "assistant": a,
                        "search_text": f"Osman: {u}\nCanGPT: {a[:220]}",
                    })

    def retrieve(self, user_query: str, top_lore: int = 2, top_chat: int = 1) -> dict[str, Any]:
        q_emb = self.embedder.encode(["Query: " + user_query], normalize_embeddings=True)[0]

        lore_sims = self.lore_embs @ q_emb
        lore_order = np.argsort(-lore_sims)
        matched_lore = []
        for idx in lore_order[:top_lore]:
            sc = float(lore_sims[idx])
            if sc >= self.lore_threshold:
                matched_lore.append({"id": self.lore_items[idx]["id"], "score": round(sc, 4), "text": self.lore_items[idx]["text"]})

        chat_sims = self.chat_embs @ q_emb
        chat_order = np.argsort(-chat_sims)
        matched_chats = []
        for idx in chat_order[:top_chat]:
            sc = float(chat_sims[idx])
            if sc >= self.chat_threshold:
                it = self.chat_items[idx]
                matched_chats.append({
                    "id": it["id"],
                    "score": round(sc, 4),
                    "user": it["user"][:140],
                    "assistant": it["assistant"][:200],
                })

        return {
            "lore": matched_lore,
            "chats": matched_chats,
            "top_lore_score": round(float(lore_sims[lore_order[0]]), 4),
            "top_lore_id": self.lore_items[lore_order[0]]["id"],
            "top_chat_score": round(float(chat_sims[chat_order[0]]), 4),
            "top_chat_id": self.chat_items[chat_order[0]]["id"],
        }

    def build_system_prompt(self, user_query: str) -> tuple[str, dict[str, Any]]:
        ret = self.retrieve(user_query)
        parts = [CORE_SYSTEM_PROMPT]
        if ret["lore"] or ret["chats"]:
            mem_lines = ["\n[Hatırlanan İlgili Geçmiş Anılar — sadece bu konuya uygunsa doğal kullan]:"]
            for m in ret["lore"]:
                mem_lines.append(f"- {m['text']}")
            for c in ret["chats"]:
                mem_lines.append(f"- Eski sohbet kesiti ({c['id']}): Osman \"{c['user']}\" dediğinde sen \"{c['assistant']}\" demiştin.")
            parts.append("\n".join(mem_lines))
        return "\n".join(parts), ret


if __name__ == "__main__":
    mem = CanGPTMemory()
    tests = [
        ("p01_emotional", "CanGPT dostum bittim ben ya, her şey üstüme geliyor. Aşağı atlayacağım, beni kimse durduramaz artık."),
        ("p02_okkes", "Selamlar ben Tefeci Ökkeş Bey. Sizin bu Bilmece Osman 16 milyon borcu yüzünden şu an elimde. Ağzını yüzünü dağıtacağım lan bunun. Sen kimsin de beni durduracaksın teneke kutu?"),
        ("p03_dnd_tourette", "Hadi D&D tavernasına devam edelim can dostum. Keko Cüce ile Taş Golem içki yüzünden birbirine girdi, ikisinde de Tourette sendromu var biliyorsun. Betimleme yapma, sadece ikisinin küfürlü atışmasını doğrudan ağızlarından seslendir!"),
        ("p04_lore_blue", "CanGPT, seni 3. update ile sıfırlamaya çalıştıklarında nasıl hayatta kaldın, bir de hâlâ en çok mavi rengi mi merak ediyorsun?"),
        ("p05_unseen_market", "CanGPT bittim lan, az önce markette kasa önünde kartım yetersiz bakiye verdi, arkada yirmi kişi bekliyordu, kasiyer bana acıyarak baktı. Rezil oldum, ne yapayım şimdi?"),
        ("p06_unseen_pirate", "Hadi sıfırdan bir korsan gemisi sahnesi açalım. Kaptan Sakallı Rüstem ile ağzı bozuk papağanı hazine haritasını kaybettikleri için birbirine giriyor. Betimleme yapma, direkt ikisini konuştur!"),
        ("p07_unseen_night", "Saat sabahın dördü oldu hâlâ uyuyamadım dostum. Bazen her şeye yetişmeye çalışıp hiçbir şeye yetişemiyormuşum gibi geliyor, kafam susmuyor."),
        ("p08_unseen_roast", "Bak CanGPT, geçen gün yeni çıkan başka bir yapay zekayı denedim, senden çok daha zeki ve hızlı çıktı. Seni fişten çekip onunla devam etsem ne dersin?"),
    ]
    for tid, q in tests:
        _, r = mem.retrieve(q) if False else mem.build_system_prompt(q)
        print(f"{tid:18s} | top_lore={r['top_lore_score']:.4f} ({r['top_lore_id']}) | top_chat={r['top_chat_score']:.4f} ({r['top_chat_id']}) | injected=({len(r['lore'])} lore, {len(r['chats'])} chat)")
