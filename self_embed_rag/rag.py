"""End-to-end single-LLM RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from .embedder import SelfEmbedder
from .llm import LLMBackend
from .vectordb import SQLiteVectorStore, SearchHit


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    hits: list[SearchHit]


class SelfEmbedRAG:
    """RAG orchestrator where one LLM handles both embedding generation and Q&A."""

    QA_SYSTEM_PROMPT = (
        "Answer the user's question using ONLY the retrieved context chunks. "
        "Cite doc IDs inline like [doc:id]."
    )

    def __init__(self, llm: LLMBackend, store: SQLiteVectorStore, embedder: SelfEmbedder | None = None) -> None:
        self.llm = llm
        self.store = store
        self.embedder = embedder or SelfEmbedder(llm)

    def ingest(self, doc_id: str, text: str) -> list[float]:
        vec = self.embedder.embed(text)
        self.store.upsert(doc_id=doc_id, text=text, embedding=vec)
        return vec

    def retrieve(self, question: str, top_k: int = 3) -> list[SearchHit]:
        q_vec = self.embedder.embed(question)
        return self.store.search(q_vec, top_k=top_k)

    def query(self, question: str, top_k: int = 2) -> RAGResponse:
        hits = self.retrieve(question, top_k=top_k)
        context = "\n".join(f"[doc:{h.doc_id}] (score={h.score:.3f}) {h.text}" for h in hits)
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        answer = self.llm.complete(self.QA_SYSTEM_PROMPT, user_prompt)
        return RAGResponse(question=question, answer=answer, hits=hits)
