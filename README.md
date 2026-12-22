# self-embed-rag (Proof of Concept)

> **Status:** Experimental **Proof of Concept (PoC)** — open for community ideas, benchmarks, and PRs.

Traditional RAG pipelines require **two separate models**: an **embedding model** (to index chunks) and a **generative LLM** (to answer queries). That introduces embedding-space mismatch, extra model dependencies, and dual-API management.

**`self-embed-rag` explores a single-LLM alternative:**
The **same LLM** that answers your questions also generates the vector embeddings stored in your vector database.

```text
Document / Query ──▶ [Single LLM + Semantic Basis] ──▶ L2-normalized vector ∈ ℝ^D ──▶ [SQLite Vector DB]
                                                                                              │
Final Answer ◀────── [Same LLM Q&A] ◀────────────── Top-K Cosine Retrieval ◀──────────────────┘
```

## Core Idea (PoC)
1. **Model-Aligned Vectors:** Instead of relying on an external embedding model's latent space, the answering LLM projects text onto a shared, interpretable **semantic concept basis** (`[0.0, 1.0]^D`), L2-normalized and stored in SQLite (`SQLiteVectorStore`).
2. **Zero External Dependencies:** Pure Python 3.11+ standard library (`sqlite3`, `urllib`, `json`). Includes `OfflinePoCLLM` for deterministic zero-cost testing and `OpenAICompatibleLLM` for live endpoints.
3. **Why PoC / Known Trade-offs:**
   - Using a chat LLM per chunk at index time can cost *more* tokens than a tiny embedding model unless batched or run on a local model (e.g. Ollama/vLLM).
   - A small concept basis ($D = 10$–$64$) prioritizes intent alignment over exact keyword matching.

## Open Areas for Contributors
- [ ] **Hybrid Retrieval:** Combine BM25 lexical scoring with LLM self-embeddings.
- [ ] **Batch Projection:** Score multiple chunks in a single LLM call to cut token overhead.
- [ ] **Adaptive Basis Learning:** Auto-generate domain-specific basis dimensions from a corpus sample.
- [ ] **Benchmarks:** Compare retrieval recall vs `text-embedding-3-small` on BEIR / technical docs.

## Quick Start

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Run offline PoC demo (zero API cost)
python3 demo.py

# Or run with any OpenAI-compatible single LLM endpoint
export OPENAI_API_KEY="sk-..."
export LLM_MODEL="gpt-4o-mini"
python3 demo.py
```
