"""Module d'indexation et de recherche hybride (Phase 3 — Ask TAGO)."""

from ask_tago.retrieval.bm25_index import LegalBM25Index, fold_accents, tokenize_legal_fr
from ask_tago.retrieval.hybrid import (
    CohereReranker,
    CrossEncoderReranker,
    HybridLegalRetriever,
    reciprocal_rank_fusion,
)
from ask_tago.retrieval.schemas import IndexBuildReport, RetrievalFilters, RetrievedChunk
from ask_tago.retrieval.vector_store import DenseVectorIndex, chunk_id_to_uuid

__all__ = [
    "CohereReranker",
    "CrossEncoderReranker",
    "DenseVectorIndex",
    "HybridLegalRetriever",
    "IndexBuildReport",
    "LegalBM25Index",
    "RetrievalFilters",
    "RetrievedChunk",
    "chunk_id_to_uuid",
    "fold_accents",
    "reciprocal_rank_fusion",
    "tokenize_legal_fr",
]
