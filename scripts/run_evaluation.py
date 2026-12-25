"""Point d'entrée CLI — Phase 4 : Benchmark d'ablation (BM25 vs Hybride RRF vs Hybride + Reranker)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.config import load_config  # noqa: E402
from ask_tago.evaluation.metrics import (  # noqa: E402
    AblationSummary,
    EvalCase,
    evaluate_retrieval_mode,
    render_ieee_latex_table,
)
from ask_tago.retrieval.bm25_index import LegalBM25Index  # noqa: E402
from ask_tago.retrieval.hybrid import CrossEncoderReranker, HybridLegalRetriever  # noqa: E402
from ask_tago.retrieval.vector_store import DenseVectorIndex  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask TAGO — Phase 4 : Étude d'ablation empirique sur le benchmark Golden Niger (N=20)"
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument(
        "--golden-file",
        type=Path,
        default=None,
        help="Chemin vers golden_questions_niger.json (défaut : <eval_dir>/golden_questions_niger.json).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--skip-reranker", action="store_true", help="N'évalue que BM25 et Hybride RRF")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    index_dir = PROJECT_ROOT / cfg.paths.index_dir
    eval_dir = PROJECT_ROOT / cfg.paths.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    golden_file = args.golden_file or (eval_dir / "golden_questions_niger.json")

    raw_cases = json.loads(golden_file.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw_cases]
    print(f"Chargé {len(cases)} questions Golden depuis {golden_file}")

    bm25 = LegalBM25Index.load(index_dir / "bm25_index.pkl")
    dense = DenseVectorIndex(
        qdrant_path=index_dir / "qdrant_db",
        collection_name=cfg.retrieval.qdrant_collection,
        embedding_model=cfg.retrieval.embedding_model,
        device=args.device,
    )
    reranker = None if args.skip_reranker else CrossEncoderReranker(
        model_name=cfg.retrieval.reranker_model,
        device=args.device,
    )

    summaries: List[AblationSummary] = []
    try:
        # 1. BM25 seul
        r_bm25 = HybridLegalRetriever(bm25_index=bm25, dense_index=None, reranker=None, final_top_k=args.top_k)
        s_bm25 = evaluate_retrieval_mode(
            mode_name="BM25 seul",
            cases=cases,
            retrieve_fn=lambda q, f: r_bm25.retrieve(q, filters=f, top_k=args.top_k, use_reranker=False),
            k=args.top_k,
        )
        summaries.append(s_bm25)

        # 2. Hybride RRF (BM25 + Dense E5-base)
        r_rrf = HybridLegalRetriever(
            bm25_index=bm25,
            dense_index=dense,
            reranker=None,
            bm25_top_k=cfg.retrieval.bm25_top_k,
            dense_top_k=cfg.retrieval.dense_top_k,
            rrf_k=cfg.retrieval.rrf_k,
            rrf_top_k=cfg.retrieval.rrf_top_k,
            final_top_k=args.top_k,
        )
        s_rrf = evaluate_retrieval_mode(
            mode_name="Hybride RRF (BM25 + E5)",
            cases=cases,
            retrieve_fn=lambda q, f: r_rrf.retrieve(q, filters=f, top_k=args.top_k, use_reranker=False),
            k=args.top_k,
        )
        summaries.append(s_rrf)

        # 3. Hybride RRF + Cross-Encoder Reranker (BGE-Reranker-v2-m3)
        if reranker is not None:
            r_full = HybridLegalRetriever(
                bm25_index=bm25,
                dense_index=dense,
                reranker=reranker,
                bm25_top_k=cfg.retrieval.bm25_top_k,
                dense_top_k=cfg.retrieval.dense_top_k,
                rrf_k=cfg.retrieval.rrf_k,
                rrf_top_k=cfg.retrieval.rrf_top_k,
                final_top_k=args.top_k,
            )
            s_full = evaluate_retrieval_mode(
                mode_name="Hybride RRF + Reranker",
                cases=cases,
                retrieve_fn=lambda q, f: r_full.retrieve(q, filters=f, top_k=args.top_k, use_reranker=True),
                k=args.top_k,
            )
            summaries.append(s_full)
    finally:
        dense.close()

    report_path = eval_dir / "ablation_report.json"
    report_path.write_text(
        json.dumps([s.model_dump() for s in summaries], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    latex_table = render_ieee_latex_table(summaries)
    latex_path = eval_dir / "ieee_ablation_table.tex"
    latex_path.write_text(latex_table, encoding="utf-8")

    print(f"\n=== Bilan d'ablation (Benchmark Golden Niger, N={len(cases)}) ===")
    print(f"{'Configuration':<28} | {'Hit@1':>6} | {'Rec@5':>6} | {'MRR@5':>6} | {'nDCG@5':>6} | {'Lat.(ms)':>8}")
    print("-" * 74)
    for s in summaries:
        print(
            f"{s.mode_name:<28} | {s.hit_at_1:>6.3f} | {s.recall_at_5:>6.3f} | "
            f"{s.mrr_at_5:>6.3f} | {s.ndcg_at_5:>6.3f} | {s.avg_latency_ms:>8.1f}"
        )
    print(f"\nRapport JSON  : {report_path}")
    print(f"Tableau LaTeX : {latex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
