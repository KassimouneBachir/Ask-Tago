"""Point d'entrée CLI — Phase 3 : Test de recherche hybride (BM25 + Qdrant + RRF + Reranker)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.config import load_config  # noqa: E402
from ask_tago.retrieval.bm25_index import LegalBM25Index  # noqa: E402
from ask_tago.retrieval.hybrid import CrossEncoderReranker, HybridLegalRetriever  # noqa: E402
from ask_tago.retrieval.schemas import RetrievalFilters  # noqa: E402
from ask_tago.retrieval.vector_store import DenseVectorIndex  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask TAGO — Phase 3 : Interroger le moteur de recherche hybride"
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--query", "-q", type=str, required=True, help="Question juridique, fiscale ou douanière")
    parser.add_argument("--domain", type=str, default=None, help="Filtre domaine (ex: fiscalite_niger)")
    parser.add_argument("--jurisdiction", type=str, default=None, help="Filtre juridiction (OHADA, Niger, UEMOA)")
    parser.add_argument("--min-year", type=int, default=None, help="Année d'entrée en vigueur minimale")
    parser.add_argument("--top-k", type=int, default=5, help="Nombre de chunks à afficher")
    parser.add_argument("--bm25-only", action="store_true", help="Interroger uniquement BM25")
    parser.add_argument("--no-rerank", action="store_true", help="Désactiver le Cross-Encoder Reranker")
    parser.add_argument("--device", type=str, default=None, help="Device PyTorch ('cpu', 'cuda')")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    index_dir = args.index_dir or (PROJECT_ROOT / cfg.paths.index_dir)

    bm25_path = index_dir / "bm25_index.pkl"
    if not bm25_path.exists():
        print(f"Erreur : index BM25 introuvable ({bm25_path}). Lancez d'abord scripts/build_index.py.")
        return 1

    bm25 = LegalBM25Index.load(bm25_path)
    dense = None
    qdrant_path = index_dir / "qdrant_db"
    if not args.bm25_only and qdrant_path.exists():
        dense = DenseVectorIndex(
            qdrant_path=qdrant_path,
            collection_name=cfg.retrieval.qdrant_collection,
            embedding_model=cfg.retrieval.embedding_model,
            device=args.device,
        )

    reranker = None
    if not args.no_rerank and not args.bm25_only:
        reranker = CrossEncoderReranker(model_name=cfg.retrieval.reranker_model, device=args.device)

    retriever = HybridLegalRetriever(
        bm25_index=bm25,
        dense_index=dense,
        reranker=reranker,
        bm25_top_k=cfg.retrieval.bm25_top_k,
        dense_top_k=cfg.retrieval.dense_top_k,
        rrf_k=cfg.retrieval.rrf_k,
        rrf_top_k=cfg.retrieval.rrf_top_k,
        final_top_k=args.top_k,
    )

    filters = RetrievalFilters(
        domain=args.domain,
        jurisdiction=args.jurisdiction,
        effective_year_min=args.min_year,
    )
    try:
        hits = retriever.retrieve(
            query=args.query,
            filters=filters,
            top_k=args.top_k,
            use_reranker=not args.no_rerank,
        )
    finally:
        if dense is not None:
            dense.close()

    print(f"\n=== Requête : {args.query} ({len(hits)} résultats) ===")
    for i, h in enumerate(hits, start=1):
        snippet = h.text.replace("\n", " ")[:240]
        print(
            f"\n[{i}] score={h.final_score:.4f} | rrf={h.rrf_score:.4f} "
            f"(BM25=#{h.bm25_rank}, Dense=#{h.dense_rank}, Rerank={h.rerank_score})"
        )
        print(f"    Source : {h.document_title} ({h.effective_year or 'n.d.'}) | {h.domain} | p.{h.page_start}-{h.page_end}")
        print(f"    Chemin : {h.hierarchy_path}")
        print(f"    Extrait: {snippet}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
