"""Tests unitaires pour le module d'ingestion et de nettoyage Ask TAGO."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.config import CleaningConfig, ExtractionConfig, load_config  # noqa: E402
from ask_tago.ingestion.cleaner import clean_legal_text, is_cmap_corrupted  # noqa: E402
from ask_tago.ingestion.extractors import _extract_pdf_ocr, _extract_tec_structured_page  # noqa: E402
from ask_tago.ingestion.metadata_parser import parse_document_metadata  # noqa: E402


class TestIngestionUnit(unittest.TestCase):
    def test_clean_legal_text_repairs_hyphenation_ocr_and_page_numbers(self) -> None:
        cfg = CleaningConfig()
        raw = (
            "Article 1er : L'acte unifOrme relatif au drOit cOmptable\n"
            "fixe les dispo-\nsitions applicables.\n"
            "   42   \n"
            "Page 3 sur 47\n"
            "Fin du texte.\u00a0\u00a0\n\n\n\nSuite."
        )
        cleaned = clean_legal_text(raw, cfg)
        self.assertIn("uniforme relatif au droit comptable", cleaned)
        self.assertIn("dispositions applicables.", cleaned)
        self.assertNotIn("Page 3 sur 47", cleaned)
        self.assertNotIn("\n42\n", cleaned)
        self.assertIn("Fin du texte.\n\nSuite.", cleaned)

    def test_cmap_corruption_detector(self) -> None:
        corrupted = (
            "5(*/(0(17\x031\x03&08(02$\x033257$17\x03$’237,21\x03’8\x03&2’( "
            "*($&#@%()/*($&#@%()/*($&#@%()/*($&#@%()/*($&#@%()/"
        )
        normal = (
            "REPUBLIQUE DU NIGER. Loi n° 2018-19 du 27 avril 2018 portant Code des "
            "Douanes National. Article premier : Le territoire douanier comprend "
            "l'ensemble du territoire national."
        )
        self.assertTrue(is_cmap_corrupted(corrupted))
        self.assertFalse(is_cmap_corrupted(normal))

    def test_metadata_parser_extracts_tags(self) -> None:
        config = load_config(PROJECT_ROOT / "configs" / "pipeline.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            raw_root = Path(tmp)
            folder = raw_root / "03_Douanes_et_Commerce_Regional"
            folder.mkdir(parents=True)
            sample = folder / "[UEMOA-2001][OCR] Règlement n°09-2001 Code des Douanes UEMOA.pdf"
            sample.write_bytes(b"%PDF-1.4 dummy")

            meta = parse_document_metadata(sample, raw_root, config)
            self.assertEqual(meta.domain, "douanes_uemoa")
            self.assertEqual(meta.jurisdiction, "UEMOA")
            self.assertEqual(meta.effective_year, 2001)
            self.assertTrue(meta.requires_ocr)
            self.assertFalse(meta.is_tabular)
            self.assertIn("Code des Douanes UEMOA", meta.document_title)

    def test_ocr_fallback_records_warning_when_lang_fails(self) -> None:
        cfg = ExtractionConfig(ocr_lang="fra")
        warnings: list[str] = []

        def fake_run(cmd, capture_output=True, check=False):
            if cmd[0] == "pdftoppm":
                out_prefix = Path(cmd[-1])
                out_prefix.parent.mkdir(parents=True, exist_ok=True)
                (out_prefix.parent / "page-1.png").write_bytes(b"fake-png")
                return mock.Mock(returncode=0, stdout=b"", stderr=b"")
            if "-l" in cmd:
                return mock.Mock(returncode=1, stdout=b"", stderr=b"Error opening data file fra")
            return mock.Mock(returncode=0, stdout="Texte extrait".encode("utf-8"), stderr=b"")

        with mock.patch("ask_tago.ingestion.extractors._find_binary", side_effect=["pdftoppm", "tesseract"]), \
             mock.patch("ask_tago.ingestion.extractors.subprocess.run", side_effect=fake_run), \
             self.assertLogs("ask_tago.ingestion.extractors", level="WARNING") as captured:
            pages = _extract_pdf_ocr(Path("dummy.pdf"), cfg, warnings=warnings)

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0].text, "Texte extrait")
        self.assertEqual(len(warnings), 1)
        self.assertIn("fra", warnings[0])
        self.assertTrue(any("fra" in msg for msg in captured.output))

    def test_tec_structured_page_extracts_notes_nts_and_rates(self) -> None:
        words = [
            # Repeating running header (must be skipped, top < 55)
            {"text": "Section", "x0": 265, "x1": 300, "top": 14, "bottom": 24},
            # Prose chapter heading above table (must be preserved)
            {"text": "Chapitre", "x0": 55, "x1": 95, "top": 70, "bottom": 80},
            {"text": "84", "x0": 98, "x1": 110, "top": 70, "bottom": 80},
            # Table header
            {"text": "Droits", "x0": 434, "x1": 461, "top": 102, "bottom": 112},
            {"text": "N°", "x0": 68, "x1": 80, "top": 113, "bottom": 123},
            {"text": "N.T.S.", "x0": 127, "x1": 153, "top": 119, "bottom": 129},
            {"text": "Désignation", "x0": 220, "x1": 274, "top": 119, "bottom": 129},
            {"text": "US", "x0": 407, "x1": 420, "top": 119, "bottom": 129},
            {"text": "PC", "x0": 518, "x1": 531, "top": 119, "bottom": 129},
            {"text": "DD", "x0": 433, "x1": 446, "top": 131, "bottom": 141},
            {"text": "RS", "x0": 461, "x1": 474, "top": 131, "bottom": 141},
            {"text": "PCS", "x0": 487, "x1": 506, "top": 131, "bottom": 141},
            # 4-digit heading
            {"text": "84.29", "x0": 68, "x1": 93, "top": 160, "bottom": 170},
            {"text": "Pelles", "x0": 179, "x1": 205, "top": 160, "bottom": 170},
            # 10-digit multiline NTS row with vertically centered rates
            {"text": "8429.52.00.00", "x0": 109, "x1": 171, "top": 180, "bottom": 190},
            {"text": "Engins", "x0": 187, "x1": 218, "top": 180, "bottom": 190},
            {"text": "rotation", "x0": 187, "x1": 220, "top": 192, "bottom": 202},
            {"text": "360°", "x0": 223, "x1": 245, "top": 192, "bottom": 202},
            {"text": "u", "x0": 411, "x1": 417, "top": 186, "bottom": 196},
            {"text": "5", "x0": 437, "x1": 442, "top": 186, "bottom": 196},
            {"text": "1", "x0": 465, "x1": 470, "top": 186, "bottom": 196},
            {"text": "0,8", "x0": 490, "x1": 502, "top": 186, "bottom": 196},
            {"text": "0,5", "x0": 518, "x1": 531, "top": 186, "bottom": 196},
        ]
        fake_page = mock.Mock(height=842.0)
        fake_page.extract_words.return_value = words
        out = _extract_tec_structured_page(fake_page)
        self.assertIsNotNone(out)
        self.assertIn("Chapitre 84", out)
        self.assertNotIn("Section", out)
        self.assertIn("| 84.29 |  | Pelles |", out)
        self.assertIn("|  | 8429.52.00.00 | Engins rotation 360° | u | 5 | 1 | 0,8 | 0,5 |", out)


if __name__ == "__main__":
    unittest.main()
