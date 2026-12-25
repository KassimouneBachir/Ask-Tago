"""Extracteurs multi-formats (4 branches ETL) pour le corpus juridique nigérien."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import docx
import pdfplumber
from pypdf import PdfReader

from ask_tago.config import ExtractionConfig
from ask_tago.ingestion.cleaner import is_cmap_corrupted
from ask_tago.ingestion.schemas import ExtractionBranch, PageContent

LOGGER = logging.getLogger(__name__)


def _find_binary(env_var: str, default_name: str) -> Optional[str]:
    override = os.getenv(env_var, "").strip()
    if override and Path(override).exists():
        return override
    if default_name in ("pdftotext", "pdftoppm"):
        poppler_dir = os.getenv("POPPLER_BIN_PATH", "").strip()
        if poppler_dir:
            for candidate_name in (default_name, f"{default_name}.exe"):
                candidate = Path(poppler_dir) / candidate_name
                if candidate.exists():
                    return str(candidate)
    return shutil.which(default_name)


def _extract_pdf_with_pdftotext(pdf_path: Path) -> List[PageContent]:
    """Branche 1b : extraction Poppler pdftotext (gère nativement les PDF OHADA chiffrés AES)."""
    pdftotext = _find_binary("PDFTOTEXT_CMD", "pdftotext")
    if not pdftotext:
        raise RuntimeError(
            "pdftotext (Poppler) est introuvable. Installez Poppler ou vérifiez PATH."
        )
    proc = subprocess.run(
        [pdftotext, "-enc", "UTF-8", str(pdf_path), "-"],
        capture_output=True,
        check=True,
    )
    raw = proc.stdout.decode("utf-8", errors="replace")
    # pdftotext sépare les pages par le caractère form-feed (\f)
    raw_pages = raw.split("\f")
    if raw_pages and not raw_pages[-1].strip():
        raw_pages.pop()
    return [
        PageContent(page_number=idx + 1, text=page_text)
        for idx, page_text in enumerate(raw_pages)
    ]


def _extract_pdf_native(pdf_path: Path) -> Tuple[List[PageContent], ExtractionBranch]:
    """Branche 1 : essaie pypdf, puis bascule sur pdftotext pour les PDF chiffrés AES."""
    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = [
            PageContent(page_number=i + 1, text=(p.extract_text() or ""))
            for i, p in enumerate(reader.pages)
        ]
        return pages, ExtractionBranch.NATIVE_PDF
    except Exception:
        pages = _extract_pdf_with_pdftotext(pdf_path)
        return pages, ExtractionBranch.POPPLER_AES_PDF


def _extract_pdf_ocr(
    pdf_path: Path,
    cfg: ExtractionConfig,
    max_pages: Optional[int] = None,
    warnings: Optional[List[str]] = None,
) -> List[PageContent]:
    """Branche 2 : rastérisation 300 DPI (pdftoppm) + Tesseract OCR français."""
    pdftoppm = _find_binary("PDFTOPPM_CMD", "pdftoppm")
    tesseract = _find_binary("TESSERACT_CMD", "tesseract")
    if not pdftoppm or not tesseract:
        raise RuntimeError(
            "pdftoppm (Poppler) et tesseract sont requis pour la branche OCR."
        )

    pages: List[PageContent] = []
    fallback_warned = False
    with tempfile.TemporaryDirectory(prefix="ask_tago_ocr_") as tmpdir:
        cmd = [pdftoppm, "-png", "-r", str(cfg.ocr_dpi)]
        if max_pages:
            cmd.extend(["-f", "1", "-l", str(max_pages)])
        cmd.extend([str(pdf_path), str(Path(tmpdir) / "page")])
        subprocess.run(cmd, capture_output=True, check=True)

        img_files = sorted(Path(tmpdir).glob("page-*.png"))
        for idx, img_path in enumerate(img_files, start=1):
            ocr_proc = subprocess.run(
                [tesseract, str(img_path), "stdout", "-l", cfg.ocr_lang, "--psm", "6"],
                capture_output=True,
                check=False,
            )
            # Repli sur langue par défaut si le pack 'fra' n'est pas installé
            if ocr_proc.returncode != 0:
                if not fallback_warned:
                    stderr_hint = ocr_proc.stderr.decode("utf-8", errors="replace").strip()
                    msg = (
                        f"Pack Tesseract '{cfg.ocr_lang}' indisponible ou en échec "
                        f"-> repli sur la langue par défaut (eng)."
                    )
                    LOGGER.warning("%s (%s) %s", msg, pdf_path.name, stderr_hint)
                    if warnings is not None:
                        warnings.append(msg)
                    fallback_warned = True
                ocr_proc = subprocess.run(
                    [tesseract, str(img_path), "stdout", "--psm", "6"],
                    capture_output=True,
                    check=True,
                )
            text = ocr_proc.stdout.decode("utf-8", errors="replace")
            pages.append(PageContent(page_number=idx, text=text))
    return pages


_HS4_CELL_RE = re.compile(r"^\[?\d{2}\.\d{2}\]?$")
_NTS10_CELL_RE = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}$")
_TARIFF_MD_HEADER = "| N° de position | N.T.S. | Désignation des marchandises | US | DD | RS | PCS | PC |"


def _group_words_into_lines(words: List[Dict], y_tol: float = 4.0) -> List[List[Dict]]:
    """Regroupe les mots pdfplumber en lignes visuelles triées de haut en bas."""
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w["top"], w["x0"]))
    lines: List[List[Dict]] = []
    cur: List[Dict] = [ordered[0]]
    cur_top = ordered[0]["top"]
    for w in ordered[1:]:
        if abs(w["top"] - cur_top) <= y_tol:
            cur.append(w)
        else:
            lines.append(sorted(cur, key=lambda item: item["x0"]))
            cur = [w]
            cur_top = w["top"]
    lines.append(sorted(cur, key=lambda item: item["x0"]))
    return lines


def _extract_tec_structured_page(page) -> Optional[str]:
    """Extrait une page tarifaire TEC (sans bordures internes) via coordonnées de colonnes.

    Conserve à la fois les notes en prose au-dessus du tableau, les positions SH à
    4 chiffres, toutes les sous-positions N.T.S. à 10 chiffres et les colonnes
    tarifaires US / DD / RS / PCS / PC.
    """
    words = page.extract_words()
    if not words:
        return None

    nts_candidates = [w for w in words if w["text"] == "N.T.S."]
    if not nts_candidates:
        return None

    # Identifier l'en-tête exact du tableau (N.T.S., US sur la même bande, DD/RS/PCS juste dessous)
    hdr = None
    for nts_w in nts_candidates:
        y0 = nts_w["top"]
        same_band = [w for w in words if abs(w["top"] - y0) <= 6.0]
        sub_band = [w for w in words if y0 + 4.0 <= w["top"] <= y0 + 30.0]
        us_w = next((w for w in same_band if w["text"] == "US"), None)
        dd_w = next((w for w in sub_band if w["text"] == "DD"), None)
        rs_w = next((w for w in sub_band if w["text"] == "RS"), None)
        pcs_w = next((w for w in sub_band if w["text"] == "PCS"), None)
        if us_w and dd_w and rs_w and pcs_w:
            pc_w = next((w for w in same_band if w["text"] == "PC"), None)
            hdr = (nts_w, us_w, dd_w, rs_w, pcs_w, pc_w)
            break

    if hdr is None:
        return None

    nts_w, us_w, dd_w, rs_w, pcs_w, pc_w = hdr
    header_bottom = max(dd_w["bottom"], rs_w["bottom"], pcs_w["bottom"]) + 2.0
    # Exclure le bloc "Droits et Taxes" situé ~16-20 pt au-dessus de N.T.S.
    header_top = nts_w["top"] - 22.0
    for w in words:
        if w["text"] in ("Droits", "UEMOA", "N°") and nts_w["top"] - 25.0 <= w["top"] <= nts_w["top"]:
            header_top = min(header_top, w["top"] - 1.0)

    # 1. Conserver les notes / intitulés de section ou chapitre au-dessus du tableau
    above_words = [w for w in words if 55.0 <= w["top"] < header_top]
    out_blocks: List[str] = []
    above_lines = [
        " ".join(w["text"] for w in ln).strip()
        for ln in _group_words_into_lines(above_words)
    ]
    above_lines = [ln for ln in above_lines if ln]
    if above_lines:
        out_blocks.append("\n".join(above_lines))

    # 2. Bornes dynamiques des colonnes tarifaires
    c_us = (us_w["x0"] + us_w["x1"]) / 2.0
    c_dd = (dd_w["x0"] + dd_w["x1"]) / 2.0
    c_rs = (rs_w["x0"] + rs_w["x1"]) / 2.0
    c_pcs = (pcs_w["x0"] + pcs_w["x1"]) / 2.0
    c_pc = (pc_w["x0"] + pc_w["x1"]) / 2.0 if pc_w else c_pcs + 28.0

    b_desig_us = us_w["x0"] - 4.0
    b_us_dd = (c_us + c_dd) / 2.0
    b_dd_rs = (c_dd + c_rs) / 2.0
    b_rs_pcs = (c_rs + c_pcs) / 2.0
    b_pcs_pc = (c_pcs + c_pc) / 2.0

    body_words = [
        w
        for w in words
        if w["top"] >= header_bottom
        and not (w["top"] > page.height - 32.0 and w["text"].isdigit())
    ]

    # Déterminer précisément le début de la colonne Désignation à partir des codes N.T.S.
    nts_data_x1 = [w["x1"] for w in body_words if _NTS10_CELL_RE.match(w["text"])]
    desig_start = (max(nts_data_x1) + 2.0) if nts_data_x1 else (nts_w["x1"] + 20.0)

    left_words: List[Dict] = []
    rate_words: List[Tuple[str, Dict]] = []
    for w in body_words:
        xc = (w["x0"] + w["x1"]) / 2.0
        if xc >= b_desig_us:
            if xc < b_us_dd:
                col = "us"
            elif xc < b_dd_rs:
                col = "dd"
            elif xc < b_rs_pcs:
                col = "rs"
            elif xc < b_pcs_pc:
                col = "pcs"
            else:
                col = "pc"
            rate_words.append((col, w))
        else:
            left_words.append(w)

    # 3. Construire les lignes visuelles puis les regrouper en lignes logiques de tableau
    visual_rows = []
    for ln in _group_words_into_lines(left_words):
        pos_parts: List[str] = []
        nts_parts: List[str] = []
        desig_parts: List[str] = []
        for w in ln:
            txt = w["text"]
            if _NTS10_CELL_RE.match(txt):
                nts_parts.append(txt)
            elif _HS4_CELL_RE.match(txt) and w["x0"] < nts_w["x0"]:
                pos_parts.append(txt)
            elif w["x0"] >= desig_start:
                desig_parts.append(txt)
            elif w["x0"] < nts_w["x0"] - 20.0:
                pos_parts.append(txt)
            else:
                nts_parts.append(txt)
        visual_rows.append(
            {
                "top": min(w["top"] for w in ln),
                "bottom": max(w["bottom"] for w in ln),
                "pos": " ".join(pos_parts).strip(),
                "nts": " ".join(nts_parts).strip(),
                "desig": " ".join(desig_parts).strip(),
            }
        )

    logical_rows: List[Dict] = []
    for vr in visual_rows:
        starts_new = not logical_rows or bool(vr["pos"]) or bool(vr["nts"])
        if not starts_new:
            prev = logical_rows[-1]
            gap = vr["top"] - prev["bottom"]
            # Un saut vertical > 2.8 pt ou une ligne précédente terminée par ':' annonce une nouvelle rubrique
            if gap > 2.8 or prev["desig"].endswith(":"):
                starts_new = True
        if starts_new:
            logical_rows.append(
                {
                    "top": vr["top"],
                    "bottom": vr["bottom"],
                    "pos": vr["pos"],
                    "nts": vr["nts"],
                    "desig": vr["desig"],
                    "us": [],
                    "dd": [],
                    "rs": [],
                    "pcs": [],
                    "pc": [],
                }
            )
        else:
            prev = logical_rows[-1]
            prev["bottom"] = max(prev["bottom"], vr["bottom"])
            if vr["desig"]:
                prev["desig"] = f"{prev['desig']} {vr['desig']}".strip()

    # 4. Rattacher chaque valeur US/DD/RS/PCS/PC à la ligne logique englobant son centre vertical
    for col, w in rate_words:
        if not logical_rows:
            break
        y_mid = (w["top"] + w["bottom"]) / 2.0
        target = next(
            (r for r in logical_rows if r["top"] - 2.0 <= y_mid <= r["bottom"] + 2.0),
            None,
        )
        if target is None:
            nearest = min(
                logical_rows,
                key=lambda r: abs(((r["top"] + r["bottom"]) / 2.0) - y_mid),
            )
            if abs(((nearest["top"] + nearest["bottom"]) / 2.0) - y_mid) <= 18.0:
                target = nearest
        if target is not None:
            target[col].append(w["text"])

    if logical_rows:
        md_rows = [_TARIFF_MD_HEADER]
        for r in logical_rows:
            cells = [
                r["pos"],
                r["nts"],
                r["desig"],
                " ".join(r["us"]),
                " ".join(r["dd"]),
                " ".join(r["rs"]),
                " ".join(r["pcs"]),
                " ".join(r["pc"]),
            ]
            if any(cells):
                md_rows.append("| " + " | ".join(cells) + " |")
        out_blocks.append("\n".join(md_rows))

    return "\n\n".join(out_blocks) if out_blocks else None


def _extract_pdf_tabular(
    pdf_path: Path, max_pages: Optional[int] = None
) -> List[PageContent]:
    """Branche 4 : extraction tabulaire complète (ex. TEC SH2022) sans perte de lignes."""
    pages: List[PageContent] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        target_pages = pdf.pages[:max_pages] if max_pages else pdf.pages
        for idx, page in enumerate(target_pages, start=1):
            structured = _extract_tec_structured_page(page)
            if structured is not None:
                page_text = structured
            else:
                tables = page.extract_tables() or []
                raw_text = page.extract_text() or ""
                if tables:
                    md_blocks: List[str] = []
                    for table in tables:
                        for row in table:
                            if not row:
                                continue
                            cells = [
                                (cell or "").replace("\n", " ").strip() for cell in row
                            ]
                            if any(cells):
                                md_blocks.append("| " + " | ".join(cells) + " |")
                    table_text = "\n".join(md_blocks)
                    # Ne remplacer extract_text() que si les tableaux couvrent l'essentiel de la page
                    table_chars = sum(len(c) for c in re.findall(r"[^|\s]+", table_text))
                    raw_chars = sum(len(c) for c in raw_text.split())
                    page_text = table_text if raw_chars == 0 or table_chars >= 0.75 * raw_chars else raw_text
                else:
                    page_text = raw_text
            pages.append(PageContent(page_number=idx, text=page_text))
    return pages


def _extract_docx(docx_path: Path) -> List[PageContent]:
    """Branche 3a : extraction structurée des paragraphes et tableaux .docx."""
    document = docx.Document(str(docx_path))
    blocks: List[str] = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
            if any(cells):
                blocks.append("| " + " | ".join(cells) + " |")
    return [PageContent(page_number=1, text="\n\n".join(blocks))]


def _extract_legacy_doc(doc_path: Path) -> List[PageContent]:
    """Branche 3b : conversion LibreOffice headless (.doc -> .docx) puis extraction."""
    soffice = _find_binary("LIBREOFFICE_CMD", "soffice")
    if not soffice:
        raise RuntimeError(
            "LibreOffice (soffice) est requis pour convertir les fichiers .doc."
        )
    with tempfile.TemporaryDirectory(prefix="ask_tago_doc_") as tmpdir:
        subprocess.run(
            [
                soffice,
                "--headless",
                "--convert-to",
                "docx",
                "--outdir",
                tmpdir,
                str(doc_path),
            ],
            capture_output=True,
            check=True,
        )
        converted = Path(tmpdir) / f"{doc_path.stem}.docx"
        if not converted.exists():
            raise RuntimeError(f"Échec de conversion LibreOffice pour {doc_path.name}")
        return _extract_docx(converted)


def extract_document(
    file_path: Path,
    requires_ocr: bool,
    is_tabular: bool,
    cfg: ExtractionConfig,
    skip_ocr: bool = False,
    max_pages: Optional[int] = None,
) -> Tuple[List[PageContent], ExtractionBranch, List[str]]:
    """Route chaque document vers sa branche d'extraction optimale."""
    ext = file_path.suffix.lower()
    warnings: List[str] = []

    if ext == ".docx":
        return _extract_docx(file_path), ExtractionBranch.DOCX, warnings

    if ext == ".doc":
        return _extract_legacy_doc(file_path), ExtractionBranch.LEGACY_DOC, warnings

    if ext != ".pdf":
        raise ValueError(f"Extension non prise en charge : {ext}")

    if is_tabular:
        pages = _extract_pdf_tabular(file_path, max_pages=max_pages)
        return pages, ExtractionBranch.TABULAR_PDF, warnings

    if requires_ocr:
        if skip_ocr:
            warnings.append("OCR ignoré (--skip-ocr activé).")
            return [], ExtractionBranch.OCR_PDF, warnings
        pages = _extract_pdf_ocr(file_path, cfg, max_pages=max_pages, warnings=warnings)
        return pages, ExtractionBranch.OCR_PDF, warnings

    # Branche 1 : PDF natif / AES avec détection automatique de scan ou CMap cassée
    pages, branch = _extract_pdf_native(file_path)
    if max_pages:
        pages = pages[:max_pages]

    non_empty = sum(1 for p in pages if len(p.text.strip()) >= cfg.min_chars_per_page_native)
    sample_text = "\n".join(p.text for p in pages[:3])

    if (pages and non_empty / len(pages) < 0.30) or is_cmap_corrupted(
        sample_text, cfg.cmap_corruption_threshold
    ):
        warnings.append(
            "Couche texte absente ou CMap corrompue détectée -> bascule automatique OCR."
        )
        if skip_ocr:
            return [], ExtractionBranch.OCR_PDF, warnings
        pages = _extract_pdf_ocr(file_path, cfg, max_pages=max_pages, warnings=warnings)
        return pages, ExtractionBranch.OCR_PDF, warnings

    return pages, branch, warnings
