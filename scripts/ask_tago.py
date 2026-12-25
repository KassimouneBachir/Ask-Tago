"""Point d'entrée CLI — Phase 4 : Interroger l'agent LangGraph à 6 nœuds Ask TAGO."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.config import load_config, load_dotenv_if_present  # noqa: E402
from ask_tago.graph.llm_client import build_llm_client  # noqa: E402
from ask_tago.graph.workflow import AskTagoAgent  # noqa: E402
from ask_tago.retrieval.bm25_index import LegalBM25Index  # noqa: E402
from ask_tago.retrieval.hybrid import (  # noqa: E402
    CohereReranker,
    CrossEncoderReranker,
    HybridLegalRetriever,
)
from ask_tago.retrieval.vector_store import DenseVectorIndex  # noqa: E402
from ask_tago.tools.tec_lookup import TECTariffTool  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask TAGO — Phase 4 : Agent juridique, fiscal et douanier LangGraph (6 nœuds)"
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--query", "-q", type=str, required=True, help="Question à poser à Ask TAGO")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["ollama", "gemini", "openai", "mock"],
        help="Fournisseur LLM (défaut: configs/pipeline.yaml)",
    )
    parser.add_argument("--model", type=str, default=None, help="Nom du modèle LLM (ex: qwen2.5:7b, gemini-2.5-flash)")
    parser.add_argument("--no-rerank", action="store_true", help="Désactiver le Reranker")
    parser.add_argument(
        "--reranker",
        type=str,
        default="local",
        choices=["local", "cohere", "none"],
        help="Backend de reranking : local (bge-reranker-v2-m3), cohere (API), ou none.",
    )
    parser.add_argument("--cohere-model", type=str, default="rerank-v3.5")
    parser.add_argument("--bm25-only", action="store_true", help="Utiliser uniquement BM25 (debug rapide)")
    parser.add_argument("--device", type=str, default=None, help="Device PyTorch ('cpu', 'cuda')")
    return parser.parse_args()


def main() -> int:
    load_dotenv_if_present(PROJECT_ROOT / ".env")
    args = parse_args()
    cfg = load_config(args.config)
    index_dir = PROJECT_ROOT / cfg.paths.index_dir

    bm25_path = index_dir / "bm25_index.pkl"
    if not bm25_path.exists():
        print(f"Erreur : index BM25 introuvable ({bm25_path}). Exécutez d'abord Phase 3.")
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
    reranker_mode = "none" if (args.no_rerank or args.bm25_only) else args.reranker
    if reranker_mode == "cohere":
        reranker = CohereReranker(model_name=args.cohere_model)
    elif reranker_mode == "local":
        reranker = CrossEncoderReranker(model_name=cfg.retrieval.reranker_model, device=args.device)

    retriever = HybridLegalRetriever(
        bm25_index=bm25,
        dense_index=dense,
        reranker=reranker,
        bm25_top_k=cfg.retrieval.bm25_top_k,
        dense_top_k=cfg.retrieval.dense_top_k,
        rrf_k=cfg.retrieval.rrf_k,
        rrf_top_k=cfg.retrieval.rrf_top_k,
        final_top_k=cfg.agent.top_k_context,
    )

    provider = args.provider or cfg.agent.llm_provider
    model = args.model or cfg.agent.llm_model
    llm = build_llm_client(provider=provider, model=model, ollama_base_url=cfg.agent.ollama_base_url)

    tec_db = PROJECT_ROOT / cfg.paths.tec_db_path
    tec_tool = TECTariffTool(tec_db) if tec_db.exists() else None

    agent = AskTagoAgent(
        retriever=retriever,
        llm_client=llm,
        tec_tool=tec_tool,
        max_retries=cfg.agent.max_retries,
        min_rerank_score=cfg.agent.min_rerank_score,
        top_k_context=cfg.agent.top_k_context,
        temperature=cfg.agent.temperature,
        use_reranker=reranker is not None,
    )

    try:
        res = agent.ask(args.query)
    finally:
        if dense is not None:
            dense.close()

    print("\n" + "=" * 78)
    print(
        f"ASK TAGO ({provider}:{model}) | Verdict: {res.critic_verdict} | "
        f"Latence: {res.latency_seconds:.2f}s | Retries: {res.retries_used}"
    )
    print(f"Domaines routés : {res.plan.domains or ['transversal']} | Juridictions : {res.plan.jurisdictions}")
    print(
        f"Audit citations : {res.verification.verified_citations}/{res.verification.total_citations_found} "
        f"(précision={res.verification.citation_precision:.2%}, ancré={res.verification.is_grounded})"
    )
    print("=" * 78 + "\n")
    print(res.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
