"""Schémas typés (Pydantic) pour la Phase 3 (Indexation et Recherche Hybride)."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """Chunk juridique restitué par le moteur hybride avec traçabilité complète des scores."""

    chunk_id: str
    doc_id: str
    domain: str
    jurisdiction: str
    document_title: str
    effective_year: Optional[int] = None
    hierarchy_path: str
    article_id: Optional[str] = None
    page_start: int
    page_end: int
    chunk_type: str
    text: str
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0


class RetrievalFilters(BaseModel):
    """Filtres de métadonnées applicables avant le classement BM25 et Qdrant."""

    domain: Optional[str] = None
    jurisdiction: Optional[str] = None
    effective_year_min: Optional[int] = None
    chunk_type: Optional[str] = None


class IndexBuildReport(BaseModel):
    """Rapport consolidé de construction des index Phase 3."""

    total_chunks: int = 0
    bm25_path: str
    qdrant_path: Optional[str] = None
    qdrant_collection: Optional[str] = None
    embedding_model: Optional[str] = None
    vector_dim: Optional[int] = None
    bm25_only: bool = False
    elapsed_seconds: float = Field(default=0.0)
