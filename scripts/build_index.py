"""Point d'entrée CLI — Phase 3 : Construction des index BM25 + Qdrant local."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.chunking.schemas import LegalChunk  # noqa: E402
from ask_tago.config import load_config  # noqa: E402
from ask_tago.retrieval.bm25_index import LegalBM25Index  # noqa: E402
from ask_tago.retrieval.schemas import IndexBuildReport  # noqa: E402
from ask_tago.retrieval.vector_store import DenseVectorIndex  # noqa: E402


def load_chunks_jsonl(jsonl_path: Path) -> List[LegalChunk]:
    chunks: List[LegalChunk] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            chunks.append(LegalChunk.model_validate_json(line))
    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask TAGO — Phase 3 : Indexation hybride (BM25 + Qdrant local)"
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--chunks-file", type=Path, default=None, help="Chemin vers chunks_all.jsonl")
    parser.add_argument("--index-dir", type=Path, default=None, help="Dossier de sortie des index")
    parser.add_argument("--embedding-model", type=str, default=None, help="Override modèle d'embeddings")
    parser.add_argument("--batch-size", type=int, default=None, help="Taille des lots d'encodage")
    parser.add_argument("--device", type=str, default=None, help="Device PyTorch ('cpu', 'cuda')")
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Construit uniquement l'index lexical BM25 (rapide, sans GPU/téléchargement).",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("ask_tago.build_index")
    args = parse_args()
    cfg = load_config(args.config)

    chunks_file = args.chunks_file or (PROJECT_ROOT / cfg.paths.chunks_dir / "chunks_all.jsonl")
    index_dir = args.index_dir or (PROJECT_ROOT / cfg.paths.index_dir)
    embedding_model = args.embedding_model or cfg.retrieval.embedding_model
    batch_size = args.batch_size or cfg.retrieval.batch_size

    if not chunks_file.exists():
        logger.error("Fichier de chunks introuvable : %s (lancez d'abord Phase 2)", chunks_file)
        return 1

    t0 = time.perf_counter()
    chunks = load_chunks_jsonl(chunks_file)
    logger.info("Chargé %d chunks depuis %s", len(chunks), chunks_file)

    bm25_path = index_dir / "bm25_index.pkl"
    logger.info("Construction de l'index lexical BM25...")
    bm25 = LegalBM25Index(chunks)
    bm25.save(bm25_path)
    logger.info("Index BM25 sauvegardé -> %s", bm25_path)

    qdrant_path = index_dir / "qdrant_db"
    vector_dim = None
    if not args.bm25_only:
        logger.info(
            "Construction de l'index vectoriel Qdrant (%s, batch=%d)...",
            embedding_model,
            batch_size,
        )
        dense = DenseVectorIndex(
            qdrant_path=qdrant_path,
            collection_name=cfg.retrieval.qdrant_collection,
            embedding_model=embedding_model,
            device=args.device,
        )
        try:
            vector_dim = dense.build(chunks, batch_size=batch_size, recreate=True)
        finally:
            dense.close()
        logger.info("Index Qdrant construit -> %s (dim=%d)", qdrant_path, vector_dim)

    elapsed = round(time.perf_counter() - t0, 2)
    report = IndexBuildReport(
        total_chunks=len(chunks),
        bm25_path=str(bm25_path),
        qdrant_path=None if args.bm25_only else str(qdrant_path),
        qdrant_collection=None if args.bm25_only else cfg.retrieval.qdrant_collection,
        embedding_model=None if args.bm25_only else embedding_model,
        vector_dim=vector_dim,
        bm25_only=args.bm25_only,
        elapsed_seconds=elapsed,
    )
    report_path = index_dir / "index_report.json"
    report_path.write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"\n[Bilan Phase 3 - Indexation] Chunks: {report.total_chunks} | "
        f"Mode: {'BM25 seul' if report.bm25_only else f'Hybride (BM25 + {embedding_model}, dim={vector_dim})'} | "
        f"Temps: {report.elapsed_seconds}s"
    )
    print(f"Rapport : {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
