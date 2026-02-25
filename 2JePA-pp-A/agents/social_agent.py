# agents/social_agent.py
import sqlite3
import time
import json
import numpy as np
from typing import Any, Dict, List, Optional
from ..llm_backends.ollama_client import OllamaClient

class SocialAgent:
    def __init__(self, name: str, llm: OllamaClient, db_path: str = "data/social_events.db", dim: int = 64):
        self.name = name
        self.llm = llm
        self.db_path = db_path
        self.dim = dim
        self._ensure_db()
        self.culture_vector = self._load_culture_vector()  # zeros if none

    def _ensure_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL,
                skill TEXT,
                outcome TEXT,
                user_rating REAL,
                latency REAL,
                text TEXT,
                embedding BLOB,
                reward REAL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _save_embedding_blob(self, emb: List[float]) -> bytes:
        return json.dumps(emb).encode("utf-8")

    def _load_culture_vector(self) -> np.ndarray:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT value FROM meta WHERE key = 'culture_vector'")
        row = cur.fetchone()
        conn.close()
        if row:
            arr = np.array(json.loads(row[0]), dtype=float)
            if arr.shape[0] == self.dim:
                return arr
            if arr.shape[0] > self.dim:
                return arr[:self.dim]
            pad = np.zeros(self.dim - arr.shape[0])
            return np.concatenate([arr, pad])
        return np.zeros(self.dim, dtype=float)

    def _persist_culture_vector(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", ("culture_vector", json.dumps(self.culture_vector.tolist())))
        conn.commit()
        conn.close()

    def ingest_event(self, event: Dict[str, Any]) -> None:
        text = event.get("text") or f"Skill {event.get('skill')} outcome {event.get('outcome')}"
        emb = self._embed_text(text)
        reward = self._compute_reward(event)
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO events(ts, skill, outcome, user_rating, latency, text, embedding, reward)
            VALUES(?,?,?,?,?,?,?,?)
        """, (time.time(), event.get("skill"), event.get("outcome"), event.get("user_feedback", {}).get("rating") if event.get("user_feedback") else None,
              event.get("latency", 0.0), text, self._save_embedding_blob(emb), reward))
        conn.commit()
        conn.close()
        self._update_culture_incremental(np.array(emb), reward)

    def _embed_text(self, text: str) -> List[float]:
        try:
            emb = self.llm.embed([text])[0]
            arr = np.array(emb, dtype=float)
            if arr.shape[0] >= self.dim:
                return arr[:self.dim].tolist()
            pad = np.zeros(self.dim - arr.shape[0], dtype=float)
            return np.concatenate([arr, pad]).tolist()
        except Exception:
            rng = np.random.RandomState(abs(hash(text)) % (2**32))
            return rng.normal(size=self.dim).tolist()

    def _compute_reward(self, ev: Dict[str, Any]) -> float:
        base = 0.0
        outcome = ev.get("outcome", "")
        if outcome == "success":
            base += 1.0
        elif outcome == "partial":
            base += 0.3
        elif outcome == "error":
            base -= 1.0
        rating = ev.get("user_feedback", {}).get("rating") if ev.get("user_feedback") else None
        if rating is not None:
            base += float(rating)
        latency = ev.get("latency", 0.0)
        base -= min(0.2, latency / 10.0)
        return base

    def _update_culture_incremental(self, emb: np.ndarray, reward: float, lr: float = 0.05):
        if reward == 0:
            return
        direction = emb / (np.linalg.norm(emb) + 1e-9)
        if reward < 0:
            direction = -direction
        self.culture_vector = (1 - lr) * self.culture_vector + lr * direction
        norm = np.linalg.norm(self.culture_vector)
        if norm > 0:
            self.culture_vector = self.culture_vector / norm
        self._persist_culture_vector()

    def skill_preference(self, skill_name: str, skill_meta_text: str) -> float:
        emb = np.array(self._embed_text(skill_meta_text))
        if np.linalg.norm(self.culture_vector) == 0 or np.linalg.norm(emb) == 0:
            return 0.5
        cos = float(np.dot(self.culture_vector, emb) / (np.linalg.norm(self.culture_vector) * np.linalg.norm(emb)))
        return (cos + 1) / 2

    def rank_skills(self, candidates: List[Dict[str, str]], k: int = 5) -> List[Dict[str, Any]]:
        scored = []
        for c in candidates:
            score = self.skill_preference(c["name"], c.get("meta", c["name"]))
            scored.append({"name": c["name"], "score": score})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]
