"""Schémas Pydantic pour les segments juridiques hiérarchiques (Phase 2)."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class LegalChunk(BaseModel):
    chunk_id: str
    doc_id: str
    domain: str
    jurisdiction: str
    document_title: str
    effective_year: Optional[int] = None
    status: str = "active"
    hierarchy_path: str
    article_id: Optional[str] = None
    page_start: int = 1
    page_end: int = 1
    chunk_type: str = "article"  # article | article_part | section | tariff_group
    token_estimate: int = 0
    text: str


class DocumentChunkStats(BaseModel):
    doc_id: str
    domain: str
    chunk_count: int
    avg_tokens: float
    max_tokens: int
    strategy: str


class ChunkingReport(BaseModel):
    total_documents: int = 0
    total_chunks: int = 0
    chunks_by_domain: Dict[str, int] = Field(default_factory=dict)
    chunks_by_type: Dict[str, int] = Field(default_factory=dict)
    avg_tokens: float = 0.0
    max_tokens: int = 0
    documents: List[DocumentChunkStats] = Field(default_factory=list)
