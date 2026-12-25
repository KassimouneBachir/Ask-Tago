"""Orchestrateur de la Phase 1 : découverte, extraction, nettoyage et export Markdown + manifest."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

from ask_tago.config import PipelineConfig
from ask_tago.ingestion.cleaner import clean_legal_text
from ask_tago.ingestion.extractors import extract_document
from ask_tago.ingestion.metadata_parser import parse_document_metadata
from ask_tago.ingestion.schemas import (
    IngestionReport,
    NormalizedDocument,
    PageContent,
)

LOGGER = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc"}


def discover_documents(raw_dir: Path) -> List[Path]:
    """Liste de manière déterministe tous les documents supportés sous data/raw/."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Dossier source introuvable : {raw_dir}")
    files = [
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.as_posix())


def _render_markdown(doc: NormalizedDocument) -> str:
    """Sérialise un document normalisé avec frontmatter YAML et marqueurs de page."""
    meta = doc.metadata
    header_lines = [
        "---",
        f'doc_id: "{meta.doc_id}"',
        f'title: "{meta.document_title}"',
        f'domain: "{meta.domain}"',
        f'jurisdiction: "{meta.jurisdiction}"',
        f"effective_year: {meta.effective_year if meta.effective_year else 'null'}",
        f'status: "{meta.status}"',
        f'extraction_branch: "{meta.extraction_branch.value if meta.extraction_branch else ""}"',
        f'source_file: "{meta.source_filename}"',
        f"page_count: {meta.page_count}",
        "---",
        "",
    ]
    body_parts = [
        f"<!-- PAGE {page.page_number} -->\n{page.text}"
        for page in doc.pages
        if page.text.strip()
    ]
    return "\n".join(header_lines) + "\n\n".join(body_parts) + "\n"


def run_normalization_pipeline(
    config: PipelineConfig,
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    skip_ocr: bool = False,
    max_pages: Optional[int] = None,
    limit: Optional[int] = None,
) -> IngestionReport:
    """Exécute la normalisation complète et écrit les Markdown + manifest.json."""
    src_root = raw_dir or config.paths.raw_dir
    out_root = output_dir or config.paths.normalized_dir
    out_root.mkdir(parents=True, exist_ok=True)

    files = discover_documents(src_root)
    if limit is not None:
        files = files[:limit]

    report = IngestionReport(total_discovered=len(files))

    for file_path in files:
        meta = parse_document_metadata(file_path, src_root, config)
        try:
            raw_pages, branch, warnings = extract_document(
                file_path=file_path,
                requires_ocr=meta.requires_ocr,
                is_tabular=meta.is_tabular,
                cfg=config.extraction,
                skip_ocr=skip_ocr,
                max_pages=max_pages,
            )
            meta.extraction_branch = branch
            meta.warnings.extend(warnings)

            if not raw_pages:
                report.skipped += 1
                report.documents.append(meta)
                LOGGER.warning("Ignoré (%s) : %s", branch.value, meta.source_filename)
                continue

            cleaned_pages = [
                PageContent(
                    page_number=p.page_number,
                    text=clean_legal_text(p.text, config.cleaning),
                )
                for p in raw_pages
            ]
            meta.page_count = len(cleaned_pages)
            meta.char_count = sum(len(p.text) for p in cleaned_pages)

            domain_out = out_root / meta.domain
            domain_out.mkdir(parents=True, exist_ok=True)
            md_file = domain_out / f"{meta.doc_id}.md"

            normalized_doc = NormalizedDocument(
                metadata=meta,
                pages=cleaned_pages,
                markdown_path=md_file.relative_to(out_root).as_posix(),
            )
            md_file.write_text(_render_markdown(normalized_doc), encoding="utf-8")

            report.succeeded += 1
            report.documents.append(meta)
            LOGGER.info(
                "OK [%s] %s -> %d p., %d car.",
                branch.value,
                meta.source_filename,
                meta.page_count,
                meta.char_count,
            )
        except Exception as exc:
            err_msg = f"{meta.source_filename}: {exc}"
            report.failed += 1
            report.errors.append(err_msg)
            meta.warnings.append(str(exc))
            report.documents.append(meta)
            LOGGER.exception("Échec sur %s", meta.source_filename)

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report
