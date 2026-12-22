"""Unit tests for self-embed-rag PoC."""

import math
import tempfile
import unittest
from pathlib import Path

from self_embed_rag.embedder import SelfEmbedder, l2_normalize
from self_embed_rag.llm import OfflinePoCLLM
from self_embed_rag.rag import SelfEmbedRAG
from self_embed_rag.vectordb import SQLiteVectorStore, cosine_similarity


class TestSelfEmbedRAG(unittest.TestCase):
    def test_l2_normalize_and_cosine(self) -> None:
        v = l2_normalize([3.0, 4.0])
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=5)

    def test_sqlite_persistence_and_single_llm_rag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "vectors.sqlite"
            llm = OfflinePoCLLM()
            store = SQLiteVectorStore(db_path)
            rag = SelfEmbedRAG(llm=llm, store=store, embedder=SelfEmbedder(llm))

            rag.ingest("security", "API token authentication and proxy security redaction.")
            rag.ingest("billing", "USDC payment settlement and escrow billing fees.")
            rag.ingest("deploy", "Docker and Kubernetes CI deployment pipeline.")
            store.close()

            # Reopen persisted SQLite DB and query using the same LLM
            store2 = SQLiteVectorStore(db_path)
            rag2 = SelfEmbedRAG(llm=llm, store=store2)
            res = rag2.query("Which doc covers API token authentication security?", top_k=2)
            self.assertEqual(res.hits[0].doc_id, "security")
            self.assertGreater(res.hits[0].score, res.hits[1].score)
            self.assertIn("[doc:security]", res.answer)
            store2.close()


if __name__ == "__main__":
    unittest.main()
