"""Runnable PoC demo for self-embed-rag (offline zero-cost mode by default)."""

import os

from self_embed_rag.llm import OfflinePoCLLM, OpenAICompatibleLLM
from self_embed_rag.rag import SelfEmbedRAG
from self_embed_rag.vectordb import SQLiteVectorStore


def main() -> None:
    use_live = bool(os.environ.get("OPENAI_API_KEY"))
    llm = OpenAICompatibleLLM() if use_live else OfflinePoCLLM()
    store = SQLiteVectorStore(":memory:")
    rag = SelfEmbedRAG(llm=llm, store=store)

    docs = {
        "auth-proxy": "keyblind injects Bearer tokens in-memory and redacts secrets from proxy responses.",
        "usdc-escrow": "SIC escrow settles USDC bounties on Base mainnet with a 0.50% protocol fee.",
        "docker-deploy": "Deployments run inside Docker containers with Kubernetes health checks and CI tests.",
    }
    for doc_id, text in docs.items():
        vec = rag.ingest(doc_id, text)
        print(f"Indexed [{doc_id}] -> vector(dim={len(vec)}) sample={vec[:4]}")

    question = "How does the proxy protect authentication tokens and secrets?"
    res = rag.query(question, top_k=2)
    print(f"\nQuestion: {res.question}")
    print("Top hits:", [(h.doc_id, h.score) for h in res.hits])
    print("Answer:", res.answer)
    store.close()


if __name__ == "__main__":
    main()
