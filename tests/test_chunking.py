"""Tests unitaires pour la Phase 2 (chunking hiérarchique par article et TEC SH2022)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.chunking.legal_splitter import split_legal_markdown  # noqa: E402
from ask_tago.chunking.pipeline import run_chunking_pipeline  # noqa: E402
from ask_tago.chunking.tariff_splitter import split_tariff_markdown  # noqa: E402
from ask_tago.config import load_config  # noqa: E402


SAMPLE_STATUTE = """---
doc_id: "fiscalite_niger__cgi_2026"
title: "Code Général des Impôts (CGI 2026)"
domain: "fiscalite_niger"
jurisdiction: "Niger"
effective_year: 2026
status: "active"
---

<!-- PAGE 1 -->
LIVRE PREMIER : IMPÔTS DIRECTS
TITRE I : IMPÔT SUR LES BÉNÉFICES
CHAPITRE I : CHAMP D'APPLICATION

Article 1er : Il est établi un impôt annuel sur les bénéfices industriels et commerciaux réalisés au Niger.

Article 2 : Sont passibles de l'impôt les sociétés de capitaux et les entreprises individuelles.

<!-- PAGE 2 -->
Article 3 bis : Les exonérations prévues par le Code des Investissements s'appliquent sous réserve d'agrément.
"""

SAMPLE_TEC = """---
doc_id: "douanes_uemoa__tarif_exterieur_commun_tec_sh2022_2022"
title: "Tarif Extérieur Commun (TEC SH2022)"
domain: "douanes_uemoa"
jurisdiction: "UEMOA"
effective_year: 2022
status: "active"
---

<!-- PAGE 10 -->
Chapitre 84 : Réacteurs nucléaires, chaudières, machines
| 84.29 | Bouteurs, niveleuses, pelles mécaniques | u | 5 | 1 | 0,8 |
| 8429.52.00.00 | Engins dont la superstructure peut effectuer une rotation de 360° | u | 5 | 1 | 0,8 |
"""


class TestChunkingUnit(unittest.TestCase):
    def test_legal_splitter_preserves_hierarchy_and_articles(self) -> None:
        chunks, strategy = split_legal_markdown(SAMPLE_STATUTE, max_tokens=800, overlap_tokens=100)
        self.assertEqual(strategy, "article_hierarchical")
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].article_id, "1er")
        self.assertIn("LIVRE PREMIER", chunks[0].hierarchy_path)
        self.assertEqual(chunks[2].article_id, "3 bis")
        self.assertEqual(chunks[2].page_start, 2)
        self.assertIn("[Code Général des Impôts (CGI 2026) (2026)", chunks[0].text)

    def test_tariff_splitter_groups_hs_codes_with_header(self) -> None:
        chunks, strategy = split_tariff_markdown(SAMPLE_TEC, max_tokens=750)
        self.assertEqual(strategy, "tariff_hs_grouping")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].article_id, "SH 84.29")
        self.assertIn("N° de position | N.T.S. | Désignation", chunks[0].text)
        self.assertIn("8429.52.00.00", chunks[0].text)

    def test_legal_splitter_enforces_max_tokens_on_giant_single_newline_blocks(self) -> None:
        long_lines = "\n".join(
            f"Disposition numéro {i} relative aux obligations déclaratives et fiscales applicables au Niger."
            for i in range(1, 120)
        )
        doc = (
            "---\n"
            'doc_id: "fiscalite_niger__test_long"\n'
            'title: "Test Long"\n'
            'domain: "fiscalite_niger"\n'
            'jurisdiction: "Niger"\n'
            "effective_year: 2026\n"
            'status: "active"\n'
            "---\n\n"
            "<!-- PAGE 1 -->\n"
            "Intro courte.\n\n"
            f"Article 1er : {long_lines}\n\n"
            "Article 2 : Disposition brève de clôture pour assurer au moins trois articles.\n\n"
            "Article 3 : Troisième disposition d'application immédiate au Journal Officiel.\n"
        )
        chunks, strategy = split_legal_markdown(doc, max_tokens=200, overlap_tokens=30)
        self.assertEqual(strategy, "article_hierarchical")
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(c.token_estimate <= 200 for c in chunks))

    def test_legal_splitter_recognizes_spelled_out_and_ocr_prefixed_articles(self) -> None:
        doc = (
            "---\n"
            'doc_id: "fiscalite_niger__lfi_test"\n'
            'title: "Loi de Finances 2026"\n'
            'domain: "fiscalite_niger"\n'
            'jurisdiction: "Niger"\n'
            "effective_year: 2026\n"
            'status: "active"\n'
            "---\n\n"
            "<!-- PAGE 1 -->\n"
            "ARTICLE VINGT-TROIS : Sont annulées les dotations budgétaires figurant en annexe.\n\n"
            "ARTICLE QUARANTE DEUX : Les crédits de paiement sont répartis par ministère.\n\n"
            "« Article 5\nLa lettre de voiture fait foi jusqu'à preuve du contraire.\n\n"
            "| : Article 15\nLe transporteur est responsable de la perte totale ou partielle.\n"
        )
        chunks, strategy = split_legal_markdown(doc, max_tokens=800, overlap_tokens=100)
        self.assertEqual(strategy, "article_hierarchical")
        art_ids = [c.article_id for c in chunks]
        self.assertEqual(art_ids, ["VINGT-TROIS", "QUARANTE DEUX", "5", "15"])

    def test_narrative_guide_with_rare_articles_uses_section_fallback_bounded(self) -> None:
        pages = []
        for p in range(1, 26):
            body = "\n".join(
                f"Page {p} ligne {i} : explication détaillée de la procédure de recours fiscal devant la DGI."
                for i in range(1, 25)
            )
            pages.append(f"<!-- PAGE {p} -->\n{body}")
        pages[10] += "\nArt. 1014 - Citation isolée du CGI.\nArticle 1er – Modèle de transaction.\nArticle 2 – Suite."
        doc = (
            "---\n"
            'doc_id: "fiscalite_niger__guide_test"\n'
            'title: "Guide Fiscal"\n'
            'domain: "fiscalite_niger"\n'
            'jurisdiction: "Niger"\n'
            "effective_year: 2019\n"
            'status: "active"\n'
            "---\n\n"
            + "\n\n".join(pages)
        )
        chunks, strategy = split_legal_markdown(doc, max_tokens=300, overlap_tokens=40)
        self.assertEqual(strategy, "section_fallback")
        self.assertTrue(all(c.token_estimate <= 300 for c in chunks))

    def test_tariff_splitter_chapter_alignment_and_hs_range(self) -> None:
        doc = (
            "---\n"
            'doc_id: "douanes_uemoa__tec_sh2022"\n'
            'title: "Tarif Extérieur Commun (TEC SH2022)"\n'
            'domain: "douanes_uemoa"\n'
            'jurisdiction: "UEMOA"\n'
            "effective_year: 2022\n"
            'status: "active"\n'
            "---\n\n"
            "<!-- PAGE 248 -->\n"
            "Chapitre 53 : Autres fibres textiles végétales\n"
            "Note : à l'exclusion des filaments synthétiques du Chapitre 54.\n"
            "| 53.04 | Sisal et autres fibres textiles | kg | 5 | 1 | 0,8 |\n"
            "| 53.11 | Tissus d'autres fibres textiles végétales | kg | 20 | 1 | 0,8 |\n"
            "<!-- PAGE 250 -->\n"
            "Chapitre 54 : Filaments synthétiques ou artificiels\n"
            "| 54.01 | Fils à coudre de filaments synthétiques | kg | 10 | 1 | 0,8 |\n"
        )
        chunks, strategy = split_tariff_markdown(doc, max_tokens=750)
        self.assertEqual(strategy, "tariff_hs_grouping")
        self.assertEqual(len(chunks), 2)
        self.assertIn("Chapitre 53", chunks[0].hierarchy_path)
        self.assertEqual(chunks[0].article_id, "SH 53.04-53.11")
        self.assertIn("Chapitre 54", chunks[1].hierarchy_path)
        self.assertEqual(chunks[1].article_id, "SH 54.01")
        self.assertTrue(all(c.token_estimate <= 750 for c in chunks))

    def test_tariff_splitter_handles_8col_empty_first_cell_nts(self) -> None:
        doc = (
            "---\n"
            'doc_id: "douanes_uemoa__tec_sh2022"\n'
            'title: "Tarif Extérieur Commun (TEC SH2022)"\n'
            'domain: "douanes_uemoa"\n'
            'jurisdiction: "UEMOA"\n'
            "effective_year: 2022\n"
            'status: "active"\n'
            "---\n\n"
            "<!-- PAGE 381 -->\n"
            "| N° de position | N.T.S. | Désignation des marchandises | US | DD | RS | PCS | PC |\n"
            "|  | 8429.52.00.00 | - Engins rotation 360° | u | 5 | 1 | 0,8 | 0,5 |\n"
        )
        chunks, strategy = split_tariff_markdown(doc, max_tokens=750)
        self.assertEqual(strategy, "tariff_hs_grouping")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].article_id, "SH 84.29")
        self.assertIn("Chapitre 84", chunks[0].hierarchy_path)
        self.assertEqual(chunks[0].text.count("| N° de position | N.T.S. |"), 1)

    def test_chunking_pipeline_isolates_tec_by_default(self) -> None:
        cfg = load_config(PROJECT_ROOT / "configs" / "pipeline.yaml")
        with tempfile.TemporaryDirectory() as tmpdir:
            norm = Path(tmpdir) / "normalized"
            out = Path(tmpdir) / "chunks"
            dom = norm / "douanes_uemoa"
            dom.mkdir(parents=True)
            (dom / "statute.md").write_text(SAMPLE_STATUTE, encoding="utf-8")
            (dom / "douanes_uemoa__tarif_ext_rieur_commun_tec_sh2022_2022.md").write_text(
                SAMPLE_TEC, encoding="utf-8"
            )
            rep_default = run_chunking_pipeline(cfg, normalized_dir=norm, output_dir=out)
            self.assertEqual(rep_default.total_documents, 1)
            self.assertNotIn("tariff_group", rep_default.chunks_by_type)

            rep_with_tec = run_chunking_pipeline(
                cfg, normalized_dir=norm, output_dir=out, include_tec=True
            )
            self.assertEqual(rep_with_tec.total_documents, 2)
            self.assertEqual(rep_with_tec.chunks_by_type.get("tariff_group"), 1)


if __name__ == "__main__":
    unittest.main()
