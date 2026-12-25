"""Extraction déterministe des métadonnées depuis l'arborescence et le nom normalisé."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional, Tuple

from ask_tago.config import PipelineConfig
from ask_tago.ingestion.schemas import DocumentMetadata

# Exemple : "[OHADA-2023][OCR] AUPSRVE - Recouvrement et voies d'exécution.pdf"
TAG_JURISDICTION_YEAR = re.compile(r"^\[([A-Za-zÀ-ÿ]+)(?:-(\d{4}))?\]")
ALL_BRACKET_TAGS = re.compile(r"\[[^\]]+\]")
SLUG_CLEANER = re.compile(r"[^a-z0-9]+")


def compute_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier pour la traçabilité."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while block := fh.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def _parse_jurisdiction_and_year(
    filename: str, default_jurisdiction: str
) -> Tuple[str, Optional[int]]:
    match = TAG_JURISDICTION_YEAR.search(filename)
    if not match:
        return default_jurisdiction, None
    jurisdiction = match.group(1)
    year = int(match.group(2)) if match.group(2) else None
    return jurisdiction, year


def _build_doc_id(domain_code: str, title: str, year: Optional[int]) -> str:
    base = SLUG_CLEANER.sub("_", title.lower()).strip("_")[:60]
    suffix = f"_{year}" if year else ""
    return f"{domain_code}__{base}{suffix}"


def parse_document_metadata(
    file_path: Path, raw_root: Path, config: PipelineConfig
) -> DocumentMetadata:
    """Construit l'objet DocumentMetadata à partir du dossier parent et du nom de fichier."""
    rel = file_path.relative_to(raw_root)
    folder_name = rel.parts[0] if len(rel.parts) > 1 else "unknown"
    domain_cfg = config.domains.get(folder_name)

    domain_code = domain_cfg.code if domain_cfg else SLUG_CLEANER.sub("_", folder_name.lower())
    default_jurisdiction = domain_cfg.default_jurisdiction if domain_cfg else "Niger"

    filename = file_path.name
    jurisdiction, year = _parse_jurisdiction_and_year(filename, default_jurisdiction)

    requires_ocr = any(
        marker.lower() in filename.lower()
        for marker in config.extraction.ocr_filename_markers
    )
    is_tabular = any(
        pattern.lower() in filename.lower()
        for pattern in config.extraction.tabular_filename_patterns
    )

    clean_title = ALL_BRACKET_TAGS.sub("", file_path.stem).strip(" -_")
    doc_id = _build_doc_id(domain_code, clean_title, year)

    return DocumentMetadata(
        doc_id=doc_id,
        source_filename=filename,
        relative_path=rel.as_posix(),
        domain=domain_code,
        jurisdiction=jurisdiction,
        document_title=clean_title,
        effective_year=year,
        status="active",
        requires_ocr=requires_ocr,
        is_tabular=is_tabular,
        sha256=compute_sha256(file_path),
    )
