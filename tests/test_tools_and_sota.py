"""Tests unitaires pour les outils déterministes (TEC SQLite, Symbolic_Calc) et le protocole SOTA."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.evaluation.metrics import AblationSummary, CaseResult  # noqa: E402
from ask_tago.evaluation.sota import (  # noqa: E402
    build_fixed_window_chunks,
    compute_paired_stats,
    render_ieee_sota_table,
    SOTASystemSummary,
)
from ask_tago.graph.llm_client import MockLLMClient  # noqa: E402
from ask_tago.graph.workflow import AskTagoAgent  # noqa: E402
from ask_tago.retrieval.bm25_index import LegalBM25Index  # noqa: E402
from ask_tago.retrieval.hybrid import CohereReranker, HybridLegalRetriever  # noqa: E402
from ask_tago.retrieval.schemas import RetrievedChunk  # noqa: E402
from ask_tago.tools.symbolic_calc import (  # noqa: E402
    compute_corporate_tax,
    compute_customs_duties,
    compute_vat,
    detect_and_compute,
)
from ask_tago.tools.tec_lookup import TECTariffTool, build_tec_sqlite_db  # noqa: E402

SAMPLE_TEC_MD = """---
doc_id: "douanes_uemoa__tec_sh2022"
title: "Tarif Extérieur Commun (TEC SH2022)"
domain: "douanes_uemoa"
jurisdiction: "UEMOA"
effective_year: 2022
status: "active"
---
<!-- PAGE 381 -->
| N° de position | N.T.S. | Désignation des marchandises | US | DD | RS | PCS | PC |
| 84.29 |  | Bouteurs, pelles mécaniques, excavateurs, autopropulsés. |  |  |  |  |  |
|  |  | Pelles mécaniques, excavateurs : |  |  |  |  |  |
|  | 8429.52.00.00 | - Engins dont la superstructure peut effectuer une rotation de 360° | u | 5 | 1 | 0,8 | 0,5 |
"""


class TestToolsAndSOTAUnit(unittest.TestCase):
    def test_tec_sqlite_exact_and_fts_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = Path(tmpdir) / "tec.md"
            db_path = Path(tmpdir) / "tec.sqlite"
            md_path.write_text(SAMPLE_TEC_MD, encoding="utf-8")

            count = build_tec_sqlite_db(md_path, db_path)
            self.assertEqual(count, 1)

            tool = TECTariffTool(db_path)
            rows = tool.lookup_by_code("8429.52.00.00")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].dd, 5.0)
            self.assertEqual(rows[0].pcs, 0.8)

            fts_rows = tool.search_by_keyword("pelles mecaniques")
            self.assertEqual(len(fts_rows), 1)
            self.assertEqual(fts_rows[0].nts, "8429.52.00.00")

            chunk = tool.format_as_chunk(rows, query_label="8429.52.00.00")
            self.assertIsNotNone(chunk)
            self.assertEqual(chunk.chunk_type, "tariff_tool")
            self.assertIn("8429.52.00.00", chunk.text)

    def test_symbolic_calc_vat_is_and_customs(self) -> None:
        vat = compute_vat(1_000_000, 19.0)
        self.assertEqual(vat.breakdown["tva"], 190_000.0)
        self.assertEqual(vat.breakdown["total_ttc"], 1_190_000.0)

        corp = compute_corporate_tax(taxable_profit=2_000_000, revenue=100_000_000)
        self.assertEqual(corp.breakdown["is"], 600_000.0)
        self.assertEqual(corp.breakdown["imf"], 1_000_000.0)
        self.assertEqual(corp.breakdown["payable"], 1_000_000.0)

        duties = compute_customs_duties(caf_value=10_000_000, dd_pct=5.0)
        self.assertEqual(duties.breakdown["border_taxes"], 730_000.0)
        self.assertEqual(duties.breakdown["tva"], 2_038_700.0)
        self.assertEqual(duties.breakdown["total_duties"], 2_768_700.0)

        auto = detect_and_compute("Calculer le montant de la TVA pour 5 000 000 FCFA HT")
        self.assertIsNotNone(auto)
        self.assertEqual(auto.breakdown["tva"], 950_000.0)

    def test_agent_abstains_on_out_of_scope_and_routes_tec_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = Path(tmpdir) / "tec.md"
            db_path = Path(tmpdir) / "tec.sqlite"
            md_path.write_text(SAMPLE_TEC_MD, encoding="utf-8")
            build_tec_sqlite_db(md_path, db_path)

            tool = TECTariffTool(db_path)
            empty_bm25 = LegalBM25Index([])
            retriever = HybridLegalRetriever(bm25_index=empty_bm25, dense_index=None, reranker=None)
            agent = AskTagoAgent(
                retriever=retriever,
                llm_client=MockLLMClient(),
                tec_tool=tool,
                use_reranker=False,
            )

            # Out-of-scope -> abstention propre
            oos = agent.ask("Quelle est la météo et la température prévue demain à Niamey ?")
            self.assertTrue(oos.abstained)
            self.assertEqual(oos.critic_verdict, "ABSTAIN")

            # Code SH -> routage déterministe vers l'outil SQLite + Symbolic_Calc
            hs_res = agent.ask(
                "Calculer les droits de douane pour SH 8429.52.00.00 valeur CAF 10 000 000 FCFA"
            )
            self.assertFalse(hs_res.abstained)
            self.assertEqual(hs_res.retrieved_chunks[0].chunk_type, "tariff_tool")
            self.assertIsNotNone(hs_res.calc_result)
            self.assertEqual(hs_res.calc_result.breakdown["total_duties"], 2_768_700.0)

    def test_fixed_window_chunker_and_paired_stats_and_latex(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = Path(tmpdir) / "fiscalite_niger"
            dom.mkdir()
            (dom / "doc.md").write_text(
                "---\ndoc_id: \"d1\"\ntitle: \"CGI\"\ndomain: \"fiscalite_niger\"\njurisdiction: \"Niger\"\n---\n"
                "<!-- PAGE 1 -->\n" + ("Article de loi fiscal au Niger. " * 200),
                encoding="utf-8",
            )
            fw = build_fixed_window_chunks(Path(tmpdir), window_tokens=200, overlap_tokens=40)
            self.assertGreaterEqual(len(fw), 3)
            self.assertTrue(all(c.chunk_type == "fixed_window" for c in fw))

        b_cases = [
            CaseResult(case_id=f"Q{i}", hit_at_1=0.0, recall_at_5=1.0, mrr_at_5=0.5, ndcg_at_5=0.5)
            for i in range(10)
        ]
        s_cases = [
            CaseResult(case_id=f"Q{i}", hit_at_1=1.0, recall_at_5=1.0, mrr_at_5=1.0, ndcg_at_5=1.0)
            for i in range(10)
        ]
        base = AblationSummary(
            mode_name="Base", num_cases=10, hit_at_1=0.0, recall_at_5=1.0, mrr_at_5=0.5, ndcg_at_5=0.5, avg_latency_ms=10.0, per_case=b_cases
        )
        sys_sum = AblationSummary(
            mode_name="AskTAGO", num_cases=10, hit_at_1=1.0, recall_at_5=1.0, mrr_at_5=1.0, ndcg_at_5=1.0, avg_latency_ms=20.0, per_case=s_cases
        )
        stat = compute_paired_stats(base, sys_sum)
        self.assertEqual(stat.mcnemar_b, 0)
        self.assertEqual(stat.mcnemar_c, 10)
        self.assertTrue(stat.significant_at_005)

        tex = render_ieee_sota_table(
            [SOTASystemSummary(mode_name="AskTAGO", ir_summary=sys_sum, oos_count=5, oos_abstention_rate=1.0, citation_precision_avg=1.0)],
            stat_tests=[stat],
        )
        self.assertIn(r"\begin{table*}", tex)
        self.assertIn("McNemar", tex)

    def test_cohere_reranker_parses_v2_response(self) -> None:
        from unittest import mock

        cands = [
            RetrievedChunk(
                chunk_id="c1", doc_id="d1", domain="fiscalite_niger", jurisdiction="Niger",
                document_title="CGI", hierarchy_path="Art 1", page_start=1, page_end=1,
                chunk_type="article", text="Autre article", final_score=0.1,
            ),
            RetrievedChunk(
                chunk_id="c2", doc_id="d2", domain="droit_affaires_societes", jurisdiction="Niger",
                document_title="Décret 2014-503", hierarchy_path="Art 5", page_start=2, page_end=2,
                chunk_type="article", text="Capital SARL 100 000 FCFA", final_score=0.05,
            ),
        ]
        fake_resp = mock.Mock(status_code=200)
        fake_resp.json.return_value = {
            "results": [
                {"index": 1, "relevance_score": 0.94},
                {"index": 0, "relevance_score": 0.12},
            ]
        }
        fake_resp.raise_for_status.return_value = None
        fake_client = mock.MagicMock()
        fake_client.__enter__.return_value.post.return_value = fake_resp

        with mock.patch("httpx.Client", return_value=fake_client):
            rr = CohereReranker(model_name="rerank-v3.5", api_key="test-key")
            out = rr.rerank("capital SARL Niger", cands, top_k=2)

        self.assertEqual(out[0].chunk_id, "c2")
        self.assertAlmostEqual(out[0].rerank_score, 0.94, places=4)


if __name__ == "__main__":
    unittest.main()
