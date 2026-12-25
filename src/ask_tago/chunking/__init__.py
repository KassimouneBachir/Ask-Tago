"""Module de découpage hiérarchique et tarifaire (Phase 2 — Ask TAGO)."""

from ask_tago.chunking.legal_splitter import split_legal_markdown
from ask_tago.chunking.pipeline import run_chunking_pipeline
from ask_tago.chunking.schemas import ChunkingReport, DocumentChunkStats, LegalChunk
from ask_tago.chunking.tariff_splitter import extract_hs4_heading, split_tariff_markdown

__all__ = [
    "ChunkingReport",
    "DocumentChunkStats",
    "LegalChunk",
    "extract_hs4_heading",
    "run_chunking_pipeline",
    "split_legal_markdown",
    "split_tariff_markdown",
]
