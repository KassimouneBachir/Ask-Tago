"""Schémas de données Pydantic pour la phase d'ingestion et de normalisation."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class ExtractionBranch(str, Enum):
    NATIVE_PDF = "native_pdf"
    POPPLER_AES_PDF = "poppler_aes_pdf"
    OCR_PDF = "ocr_pdf"
    TABULAR_PDF = "tabular_pdf"
    DOCX = "docx"
    LEGACY_DOC = "legacy_doc"


class DocumentMetadata(BaseModel):
    doc_id: str
    source_filename: str
    relative_path: str
    domain: str
    jurisdiction: str
    document_title: str
    effective_year: Optional[int] = None
    status: str = "active"
    requires_ocr: bool = False
    is_tabular: bool = False
    extraction_branch: Optional[ExtractionBranch] = None
    page_count: int = 0
    char_count: int = 0
    sha256: str = ""
    warnings: List[str] = Field(default_factory=list)


class PageContent(BaseModel):
    page_number: int
    text: str


class NormalizedDocument(BaseModel):
    metadata: DocumentMetadata
    pages: List[PageContent]
    markdown_path: Optional[str] = None
    processed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class IngestionReport(BaseModel):
    total_discovered: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    documents: List[DocumentMetadata] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
