"""Orchestrateur de la Phase 2 : chunking du corpus normalisé et export JSONL."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from ask_tago.chunking.legal_splitter import split_legal_markdown
from ask_tago.chunking.schemas import ChunkingReport, DocumentChunkStats, LegalChunk
from ask_tago.chunking.tariff_splitter import split_tariff_markdown
from ask_tago.config import PipelineConfig

LOGGER = logging.getLogger(__name__)


def run_chunking_pipeline(
    config: PipelineConfig,
    normalized_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    max_tokens: int = 800,
    overlap_tokens: int = 100,
    include_tec: bool = False,
) -> ChunkingReport:
    """Découpe les Markdown normalisés et exporte chunks_all.jsonl + par domaine.

    Par défaut, le TEC SH2022 (catalogue tabulaire destiné à un outil structuré dédié)
    est isolé du corpus RAG actif afin de ne pas perturber la recherche juridique.
    """
    src_root = normalized_dir or config.paths.normalized_dir
    out_root = output_dir or config.paths.chunks_dir
    out_root.mkdir(parents=True, exist_ok=True)

    md_files = sorted(src_root.rglob("*.md"), key=lambda p: p.as_posix())
    if not md_files:
        raise FileNotFoundError(f"Aucun fichier Markdown trouvé dans {src_root}")

    all_chunks: List[LegalChunk] = []
    by_domain: Dict[str, List[LegalChunk]] = defaultdict(list)
    doc_stats: List[DocumentChunkStats] = []
    active_docs = 0

    for md_path in md_files:
        md_text = md_path.read_text(encoding="utf-8")
        is_tec = "tec_sh2022" in md_path.stem.lower() or "tarif_ext" in md_path.stem.lower()

        if is_tec and not include_tec:
            LOGGER.info("ISOLÉ [tec_excluded] %s (passer --include-tec pour l'inclure)", md_path.name)
            continue

        active_docs += 1
        if is_tec:
            doc_chunks, strategy = split_tariff_markdown(md_text, max_tokens=min(max_tokens, 750))
        else:
            doc_chunks, strategy = split_legal_markdown(
                md_text, max_tokens=max_tokens, overlap_tokens=overlap_tokens
            )

        if not doc_chunks:
            LOGGER.warning("Aucun chunk généré pour %s", md_path.name)
            continue

        all_chunks.extend(doc_chunks)
        domain = doc_chunks[0].domain
        by_domain[domain].extend(doc_chunks)

        toks = [c.token_estimate for c in doc_chunks]
        doc_stats.append(
            DocumentChunkStats(
                doc_id=doc_chunks[0].doc_id,
                domain=domain,
                chunk_count=len(doc_chunks),
                avg_tokens=round(sum(toks) / len(toks), 1),
                max_tokens=max(toks),
                strategy=strategy,
            )
        )
        LOGGER.info(
            "OK [%s] %s -> %d chunks (moy. %.0f tok, max %d)",
            strategy,
            md_path.name,
            len(doc_chunks),
            sum(toks) / len(toks),
            max(toks),
        )

    report = ChunkingReport(total_documents=active_docs, documents=doc_stats)

    # Export JSONL global + par domaine
    all_path = out_root / "chunks_all.jsonl"
    with all_path.open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(chunk.model_dump_json() + "\n")

    for domain, d_chunks in sorted(by_domain.items()):
        d_path = out_root / f"chunks_{domain}.jsonl"
        with d_path.open("w", encoding="utf-8") as fh:
            for chunk in d_chunks:
                fh.write(chunk.model_dump_json() + "\n")
        report.chunks_by_domain[domain] = len(d_chunks)

    type_counts: Dict[str, int] = defaultdict(int)
    for c in all_chunks:
        type_counts[c.chunk_type] += 1
    report.chunks_by_type = dict(type_counts)
    report.total_chunks = len(all_chunks)
    if all_chunks:
        all_toks = [c.token_estimate for c in all_chunks]
        report.avg_tokens = round(sum(all_toks) / len(all_toks), 1)
        report.max_tokens = max(all_toks)

    report_path = out_root / "chunking_report.json"
    report_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report
