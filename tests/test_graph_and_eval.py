"""Tests unitaires pour la Phase 4 (graphe LangGraph à 6 nœuds + métriques d'évaluation)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.chunking.schemas import LegalChunk  # noqa: E402
from ask_tago.evaluation.metrics import (  # noqa: E402
    EvalCase,
    evaluate_retrieval_mode,
    render_ieee_latex_table,
)
from ask_tago.graph.llm_client import MockLLMClient  # noqa: E402
from ask_tago.graph.workflow import AskTagoAgent  # noqa: E402
from ask_tago.retrieval.bm25_index import LegalBM25Index  # noqa: E402
from ask_tago.retrieval.hybrid import CrossEncoderReranker, HybridLegalRetriever  # noqa: E402


def _sample_corpus() -> List[LegalChunk]:
    return [
        LegalChunk(
            chunk_id="sarl_01",
            doc_id="decret_2014_503",
            domain="droit_affaires_societes",
            jurisdiction="Niger",
            document_title="Décret n°2014-503 Capital social SARL",
            effective_year=2014,
            hierarchy_path="CHAPITRE II > Article 5",
            article_id="5",
            page_start=2,
            page_end=3,
            chunk_type="article",
            token_estimate=42,
            text="[Décret n°2014-503 (2014) | Article 5]\nLe capital social minimum d'une SARL au Niger est fixé à cent mille (100.000) FCFA.",
        ),
        LegalChunk(
            chunk_id="auscgie_01",
            doc_id="auscgie_2014",
            domain="droit_affaires_societes",
            jurisdiction="OHADA",
            document_title="AUSCGIE - Sociétés commerciales et GIE",
            effective_year=2014,
            hierarchy_path="Livre 4 > Article 387",
            article_id="387",
            page_start=89,
            page_end=89,
            chunk_type="article",
            token_estimate=40,
            text="[AUSCGIE (2014) | Article 387]\nLe capital social minimum de la société anonyme est fixé à dix millions de francs CFA.",
        ),
        LegalChunk(
            chunk_id="tec_8429",
            doc_id="tec_sh2022",
            domain="douanes_uemoa",
            jurisdiction="UEMOA",
            document_title="Tarif Extérieur Commun (TEC SH2022)",
            effective_year=2022,
            hierarchy_path="Chapitre 84 > Position SH 84.29",
            article_id="SH 84.29",
            page_start=380,
            page_end=382,
            chunk_type="tariff_group",
            token_estimate=45,
            text="[TEC SH2022 | SH 84.29]\n| 8429.52.00.00 | Pelles mécaniques | u | 5 | 1 | 0,8 |",
        ),
    ]


class _HallucinatingLLM:
    """Simule un LLM inventant une balise [SOURCE_99] hors contexte pour tester le Nœud 6."""

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        return "Selon [SOURCE_1], le capital est de 100 000 FCFA, mais [SOURCE_99] ajoute une règle inventée."


class TestGraphAndEvaluationUnit(unittest.TestCase):
    def test_six_node_agent_grounds_citations_and_detects_ohada_derogation(self) -> None:
        bm25 = LegalBM25Index(_sample_corpus())
        retriever = HybridLegalRetriever(bm25_index=bm25, dense_index=None, reranker=None)
        agent = AskTagoAgent(
            retriever=retriever,
            llm_client=MockLLMClient(),
            use_reranker=False,
        )
        res = agent.ask("Quel est le capital social minimum d'une SARL au Niger ?")
        self.assertIn("droit_affaires_societes", res.plan.domains)
        self.assertTrue(res.verification.is_grounded)
        self.assertEqual(res.verification.citation_precision, 1.0)
        self.assertIn("Références juridiques vérifiées", res.answer)
        self.assertTrue(any(n.rule_type == "derogation_nationale_ohada" for n in res.normative_notes))

    def test_node_4_rewrite_triggers_on_low_rerank_score(self) -> None:
        bm25 = LegalBM25Index(_sample_corpus())
        reranker = CrossEncoderReranker(score_fn=lambda q, texts: [0.05 for _ in texts])
        retriever = HybridLegalRetriever(bm25_index=bm25, dense_index=None, reranker=reranker)
        agent = AskTagoAgent(
            retriever=retriever,
            llm_client=MockLLMClient(),
            max_retries=1,
            min_rerank_score=0.20,
            use_reranker=True,
        )
        res = agent.ask("Droits de douane position SH 8429.52.00.00")
        self.assertEqual(res.retries_used, 1)
        self.assertIn("8429.52.00.00", res.plan.detected_hs_codes)

    def test_node_6_flags_hallucinated_source_tags(self) -> None:
        bm25 = LegalBM25Index(_sample_corpus())
        retriever = HybridLegalRetriever(bm25_index=bm25, dense_index=None, reranker=None)
        agent = AskTagoAgent(retriever=retriever, llm_client=_HallucinatingLLM(), use_reranker=False)
        res = agent.ask("Capital social SARL Niger")
        self.assertFalse(res.verification.is_grounded)
        self.assertEqual(res.verification.unverified_citations, ["SOURCE_99"])
        self.assertAlmostEqual(res.verification.citation_precision, 0.5, places=4)

    def test_evaluation_metrics_and_ieee_latex_export(self) -> None:
        bm25 = LegalBM25Index(_sample_corpus())
        retriever = HybridLegalRetriever(bm25_index=bm25, dense_index=None, reranker=None)
        cases = [
            EvalCase(
                id="T1",
                question="Capital social SARL Niger",
                domain="droit_affaires_societes",
                expected_doc_substrings=["2014-503"],
                expected_keywords=["100.000"],
            ),
            EvalCase(
                id="T2",
                question="Droits SH 8429.52.00.00 pelles",
                domain="douanes_uemoa",
                expected_doc_substrings=["tec"],
                expected_keywords=["8429.52.00.00"],
            ),
        ]
        summary = evaluate_retrieval_mode(
            mode_name="BM25 seul",
            cases=cases,
            retrieve_fn=lambda q, f: retriever.retrieve(q, filters=f, top_k=5, use_reranker=False),
            k=5,
        )
        self.assertEqual(summary.hit_at_1, 1.0)
        self.assertEqual(summary.recall_at_5, 1.0)
        self.assertEqual(summary.mrr_at_5, 1.0)
        latex = render_ieee_latex_table([summary])
        self.assertIn(r"\begin{table}", latex)
        self.assertIn("BM25 seul", latex)


if __name__ == "__main__":
    unittest.main()
