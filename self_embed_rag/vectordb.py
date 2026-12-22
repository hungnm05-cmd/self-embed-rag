"""Lightweight SQLite vector database for storing and querying self-generated embeddings."""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    text: str
    score: float


class SQLiteVectorStore:
    """Persistent vector store backed by SQLite (zero external vector DB dependencies)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                doc_id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                embedding_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def upsert(self, doc_id: str, text: str, embedding: Sequence[float]) -> None:
        self.conn.execute(
            """
            INSERT INTO chunks (doc_id, text, embedding_json)
            VALUES (?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                text = excluded.text,
                embedding_json = excluded.embedding_json
            """,
            (doc_id, text, json.dumps(list(embedding))),
        )
        self.conn.commit()

    def search(self, query_embedding: Sequence[float], top_k: int = 3) -> list[SearchHit]:
        rows = self.conn.execute("SELECT doc_id, text, embedding_json FROM chunks").fetchall()
        hits: list[SearchHit] = []
        for doc_id, text, emb_json in rows:
            vec = json.loads(emb_json)
            score = cosine_similarity(query_embedding, vec)
            hits.append(SearchHit(doc_id=doc_id, text=text, score=round(score, 6)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def close(self) -> None:
        self.conn.close()
