"""Tests unitaires pour la Phase 3 (BM25 juridique, RRF, filtrage et HybridLegalRetriever)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.chunking.schemas import LegalChunk  # noqa: E402
from ask_tago.retrieval.bm25_index import LegalBM25Index, tokenize_legal_fr  # noqa: E402
from ask_tago.retrieval.hybrid import (  # noqa: E402
    CrossEncoderReranker,
    HybridLegalRetriever,
    reciprocal_rank_fusion,
)
from ask_tago.retrieval.schemas import RetrievalFilters  # noqa: E402


def _make_sample_chunks() -> List[LegalChunk]:
    return [
        LegalChunk(
            chunk_id="sarl_capital_01",
            doc_id="decret_2014_503",
            domain="droit_affaires_societes",
            jurisdiction="Niger",
            document_title="Décret n°2014-503 Capital social SARL",
            effective_year=2014,
            hierarchy_path="Article 2",
            article_id="2",
            page_start=1,
            page_end=1,
            chunk_type="article",
            token_estimate=40,
            text="[Décret n°2014-503 (2014) | Article 2]\nLe capital social minimum d'une SARL au Niger est fixé à cent mille (100 000) francs CFA.",
        ),
        LegalChunk(
            chunk_id="cgi_tva_01",
            doc_id="cgi_2026",
            domain="fiscalite_niger",
            jurisdiction="Niger",
            document_title="Code Général des Impôts (CGI 2026)",
            effective_year=2026,
            hierarchy_path="LIVRE II > Article 225",
            article_id="225",
            page_start=84,
            page_end=84,
            chunk_type="article",
            token_estimate=42,
            text="[CGI 2026 | Article 225]\nLe taux normal de la Taxe sur la Valeur Ajoutée (TVA) au Niger est fixé à 19 %.",
        ),
        LegalChunk(
            chunk_id="tec_8429_01",
            doc_id="tec_sh2022",
            domain="douanes_uemoa",
            jurisdiction="UEMOA",
            document_title="Tarif Extérieur Commun (TEC SH2022)",
            effective_year=2022,
            hierarchy_path="Chapitre 84 > Position SH 84.29",
            article_id="SH 84.29",
            page_start=310,
            page_end=310,
            chunk_type="tariff_group",
            token_estimate=45,
            text="[TEC SH2022 | SH 84.29]\n| 8429.52.00.00 | Pelles mécaniques rotation 360° | u | 5 | 1 | 0,8 |",
        ),
    ]


class _FakeDenseBackend:
    """Backend dense déterministe pour tester RRF + reranking sans modèle lourd."""

    def __init__(self, chunks: List[LegalChunk]) -> None:
        self.chunks = chunks

    def search(
        self,
        query: str,
        top_k: int = 40,
        filters: Optional[RetrievalFilters] = None,
    ) -> List[Tuple[LegalChunk, float]]:
        items = [c for c in self.chunks if not filters or not filters.domain or c.domain == filters.domain]
        # Renvoie un ordre fixe favorisant cgi_tva_01 puis sarl_capital_01
        ordered = sorted(items, key=lambda c: 0 if "tva" in c.chunk_id else 1)
        return [(c, 0.9 - i * 0.1) for i, c in enumerate(ordered[:top_k])]


class TestRetrievalUnit(unittest.TestCase):
    def test_legal_tokenizer_folds_accents_and_keeps_hs_codes(self) -> None:
        tokens = tokenize_legal_fr("Droits d'importation SH 8429.52.00.00 — TVA et Décret n°2014-503")
        self.assertIn("8429.52.00.00", tokens)
        self.assertIn("2014-503", tokens)
        self.assertIn("decret", tokens)
        self.assertIn("tva", tokens)
        self.assertNotIn("et", tokens)

    def test_bm25_index_search_filters_and_persistence(self) -> None:
        chunks = _make_sample_chunks()
        index = LegalBM25Index(chunks)

        hits = index.search("Quel est le capital social minimum d une SARL ?", top_k=3)
        self.assertEqual(hits[0][0].chunk_id, "sarl_capital_01")

        # Filtre strict sur le domaine fiscal : doit exclure la SARL
        fiscal_hits = index.search(
            "taux TVA Niger",
            top_k=3,
            filters=RetrievalFilters(domain="fiscalite_niger"),
        )
        self.assertEqual(len(fiscal_hits), 1)
        self.assertEqual(fiscal_hits[0][0].chunk_id, "cgi_tva_01")

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bm25.pkl"
            index.save(p)
            reloaded = LegalBM25Index.load(p)
            reloaded_hits = reloaded.search("8429.52.00.00 pelles", top_k=2)
            self.assertEqual(reloaded_hits[0][0].chunk_id, "tec_8429_01")

    def test_rrf_and_hybrid_reranking(self) -> None:
        chunks = _make_sample_chunks()
        bm25 = LegalBM25Index(chunks)
        dense = _FakeDenseBackend(chunks)

        # Test RRF pur
        bm25_hits = [(chunks[0], 5.0), (chunks[1], 2.0)]
        dense_hits = [(chunks[1], 0.9), (chunks[0], 0.8)]
        fused = reciprocal_rank_fusion(bm25_hits, dense_hits, rrf_k=60, top_k=2)
        self.assertEqual(len(fused), 2)
        self.assertAlmostEqual(fused[0].rrf_score, 1 / 61 + 1 / 62, places=6)

        # Test HybridLegalRetriever avec reranker factice qui booste sarl_capital_01
        reranker = CrossEncoderReranker(
            score_fn=lambda q, texts: [10.0 if "SARL" in t else 1.0 for t in texts]
        )
        retriever = HybridLegalRetriever(
            bm25_index=bm25,
            dense_index=dense,
            reranker=reranker,
            final_top_k=2,
        )
        results = retriever.retrieve("capital social SARL", top_k=2)
        self.assertEqual(results[0].chunk_id, "sarl_capital_01")
        self.assertEqual(results[0].rerank_score, 10.0)


if __name__ == "__main__":
    unittest.main()
