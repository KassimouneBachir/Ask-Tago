"""Point d'entrée CLI — Section V IEEE : Comparaison SOTA, ablation, abstention et tests statistiques."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ask_tago.config import load_config, load_dotenv_if_present  # noqa: E402
from ask_tago.evaluation.metrics import (  # noqa: E402
    AblationSummary,
    CaseResult,
    EvalCase,
    compute_ndcg_at_k,
    evaluate_retrieval_mode,
    is_chunk_relevant,
)
from ask_tago.evaluation.sota import (  # noqa: E402
    PairedStatTest,
    SOTASystemSummary,
    build_fixed_window_chunks,
    compute_paired_stats,
    render_ieee_sota_table,
)
from ask_tago.graph.llm_client import build_llm_client  # noqa: E402
from ask_tago.graph.workflow import AskTagoAgent  # noqa: E402
from ask_tago.retrieval.bm25_index import LegalBM25Index  # noqa: E402
from ask_tago.retrieval.hybrid import (  # noqa: E402
    CohereReranker,
    CrossEncoderReranker,
    HybridLegalRetriever,
)
from ask_tago.retrieval.schemas import RetrievalFilters, RetrievedChunk  # noqa: E402
from ask_tago.retrieval.vector_store import DenseVectorIndex  # noqa: E402
from ask_tago.tools.tec_lookup import TECTariffTool  # noqa: E402


class _CachingRetriever:
    """Met en cache les sorties d'un retriever pour éviter de recalculer le Cross-Encoder."""

    def __init__(self, inner: HybridLegalRetriever, cache_path: Optional[Path] = None) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self._mem: Dict[str, List[RetrievedChunk]] = {}
        if cache_path and cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            for key, items in raw.items():
                self._mem[key] = [RetrievedChunk.model_validate(x) for x in items]

    def _key(self, query: str, filters: Optional[RetrievalFilters], top_k: Optional[int], use_reranker: bool) -> str:
        f_dom = filters.domain if filters else ""
        return f"{use_reranker}|{top_k}|{f_dom}|{query.strip()}"

    def retrieve(
        self,
        query: str,
        filters: Optional[RetrievalFilters] = None,
        top_k: Optional[int] = None,
        use_reranker: bool = True,
    ) -> List[RetrievedChunk]:
        key = self._key(query, filters, top_k, use_reranker)
        if key in self._mem:
            return [c.model_copy(deep=True) for c in self._mem[key]]
        # Réutiliser toute entrée déjà en cache avec top_k >= demandé
        f_dom = filters.domain if filters else ""
        q_clean = query.strip()
        for existing_key, items in self._mem.items():
            parts = existing_key.split("|", 3)
            if len(parts) == 4 and parts[0] == str(use_reranker) and parts[2] == f_dom and parts[3] == q_clean:
                cached_k = int(parts[1]) if parts[1].isdigit() else len(items)
                if top_k is not None and cached_k >= top_k:
                    return [c.model_copy(deep=True) for c in items[:top_k]]
        hits = self.inner.retrieve(query=query, filters=filters, top_k=top_k, use_reranker=use_reranker)
        self._mem[key] = [c.model_copy(deep=True) for c in hits]
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            serial = {k: [x.model_dump() for x in v] for k, v in self._mem.items()}
            self.cache_path.write_text(json.dumps(serial, ensure_ascii=False), encoding="utf-8")
        return hits


class _CachingLLMClient:
    """Met en cache les réponses LLM sur disque pour économiser le quota API."""

    def __init__(self, inner, cache_path: Path) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self._mem: Dict[str, str] = {}
        if cache_path.exists():
            self._mem = json.loads(cache_path.read_text(encoding="utf-8"))

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        import hashlib

        key = hashlib.sha256(f"{temperature}|{system_prompt}|{user_prompt}".encode("utf-8")).hexdigest()
        if key in self._mem:
            return self._mem[key]
        out = self.inner.generate(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
        self._mem[key] = out
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._mem, ensure_ascii=False), encoding="utf-8")
        return out


def _dense_only_retrieve(
    dense: DenseVectorIndex,
    query: str,
    top_k: int = 5,
) -> List[RetrievedChunk]:
    """Baseline Mukazhanov et al. (2026) : Dense E5 seul, sans filtre ni BM25 ni reranker."""
    hits = dense.search(query, top_k=top_k, filters=None)
    return [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            domain=c.domain,
            jurisdiction=c.jurisdiction,
            document_title=c.document_title,
            effective_year=c.effective_year,
            hierarchy_path=c.hierarchy_path,
            article_id=c.article_id,
            page_start=c.page_start,
            page_end=c.page_end,
            chunk_type=c.chunk_type,
            text=c.text,
            bm25_rank=None,
            dense_rank=rank,
            rrf_score=score,
            rerank_score=None,
            final_score=score,
        )
        for rank, (c, score) in enumerate(hits, start=1)
    ]


def _evaluate_agent(
    agent: AskTagoAgent,
    in_scope_cases: List[EvalCase],
    oos_cases: List[EvalCase],
    mode_name: str,
    k: int = 5,
    mode_label_notes: Optional[List[str]] = None,
) -> SOTASystemSummary:
    results: List[CaseResult] = []
    cit_precisions: List[float] = []
    retries_list: List[int] = []

    for case in in_scope_cases:
        t0 = time.perf_counter()
        resp = agent.ask(case.question)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hits = resp.retrieved_chunks[:k]

        if resp.abstained:
            rels = [0] * k
            top_title = "ABSTAIN"
        else:
            rels = [1 if is_chunk_relevant(h, case) else 0 for h in hits]
            top_title = hits[0].document_title if hits else ""

        hit1 = float(rels[0]) if rels else 0.0
        rec_k = 1.0 if any(rels) else 0.0
        mrr = next((1.0 / rank for rank, rel in enumerate(rels, start=1) if rel == 1), 0.0)
        ndcg = compute_ndcg_at_k(rels, k=k)
        results.append(
            CaseResult(
                case_id=case.id,
                hit_at_1=hit1,
                recall_at_5=rec_k,
                mrr_at_5=round(mrr, 4),
                ndcg_at_5=round(ndcg, 4),
                top_doc_title=top_title,
                latency_ms=round(dt_ms, 1),
            )
        )
        cit_precisions.append(resp.verification.citation_precision)
        retries_list.append(resp.retries_used)

    abstained_oos = 0
    for case in oos_cases:
        resp = agent.ask(case.question)
        if resp.abstained:
            abstained_oos += 1

    n = max(1, len(results))
    ir_summary = AblationSummary(
        mode_name=mode_name,
        num_cases=len(results),
        hit_at_1=round(sum(r.hit_at_1 for r in results) / n, 4),
        recall_at_5=round(sum(r.recall_at_5 for r in results) / n, 4),
        mrr_at_5=round(sum(r.mrr_at_5 for r in results) / n, 4),
        ndcg_at_5=round(sum(r.ndcg_at_5 for r in results) / n, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 1),
        per_case=results,
    )
    return SOTASystemSummary(
        mode_name=mode_name,
        citation="Ours (LangGraph 6 nœuds + TEC SQLite + Symbolic_Calc)",
        ir_summary=ir_summary,
        oos_count=len(oos_cases),
        oos_abstention_rate=round(abstained_oos / max(1, len(oos_cases)), 4) if oos_cases else None,
        citation_precision_avg=round(sum(cit_precisions) / n, 4),
        avg_retries=round(sum(retries_list) / n, 3),
        notes=mode_label_notes or [],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask TAGO — Protocole comparatif SOTA (Section V IEEE)"
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--golden-file", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="mock",
        choices=["mock", "gemini", "ollama", "openai"],
        help="Fournisseur LLM pour le nœud 5 de l'agent complet (défaut: mock).",
    )
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument(
        "--reranker",
        type=str,
        default="local",
        choices=["local", "cohere", "none"],
        help="Backend de reranking : local (bge-reranker-v2-m3), cohere (API), ou none.",
    )
    parser.add_argument(
        "--cohere-model",
        type=str,
        default="rerank-v3.5",
        help="Modèle Cohere Rerank (défaut : rerank-v3.5).",
    )
    parser.add_argument(
        "--skip-reranker",
        action="store_true",
        help="Alias pour --reranker none (exécution rapide en ~1 min).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore le cache disque des résultats rerankés.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    load_dotenv_if_present(PROJECT_ROOT / ".env")
    args = parse_args()
    cfg = load_config(args.config)
    index_dir = PROJECT_ROOT / cfg.paths.index_dir
    eval_dir = PROJECT_ROOT / cfg.paths.eval_dir
    norm_dir = PROJECT_ROOT / cfg.paths.normalized_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    golden_file = args.golden_file or (eval_dir / "golden_questions_niger.json")

    raw_cases = json.loads(golden_file.read_text(encoding="utf-8"))
    all_cases = [EvalCase.model_validate(item) for item in raw_cases]
    in_scope = [c for c in all_cases if not c.out_of_scope]
    oos_cases = [c for c in all_cases if c.out_of_scope]
    print(f"Benchmark chargé : {len(all_cases)} questions ({len(in_scope)} in-scope, {len(oos_cases)} OOS)")

    # Charger index existants (sans JAMAIS modifier data/index/qdrant_db/)
    bm25 = LegalBM25Index.load(index_dir / "bm25_index.pkl")
    dense = DenseVectorIndex(
        qdrant_path=index_dir / "qdrant_db",
        collection_name=cfg.retrieval.qdrant_collection,
        embedding_model=cfg.retrieval.embedding_model,
        device=args.device,
    )
    tec_db = PROJECT_ROOT / cfg.paths.tec_db_path
    tec_tool = TECTariffTool(tec_db) if tec_db.exists() else None
    if tec_tool is None:
        print(f"Attention : base TEC SQLite absente ({tec_db}). Lancez scripts/build_tec_db.py.")

    # Baseline SOTA 2 (Topić et al., 2026) : chunking fenêtre fixe 512/64 (BM25 100% du corpus légal)
    print("Construction de l'index BM25 fenêtre fixe (512/64) pour Topić et al. (2026)...")
    fixed_chunks = build_fixed_window_chunks(norm_dir, window_tokens=512, overlap_tokens=64, include_tec=False)
    bm25_fixed = LegalBM25Index(fixed_chunks)
    print(f"  -> {len(fixed_chunks)} chunks à fenêtre fixe indexés (BM25).")

    reranker_mode = "none" if args.skip_reranker else args.reranker
    if reranker_mode == "cohere":
        reranker = CohereReranker(model_name=args.cohere_model)
        rerank_label = f"AskTAGO: RRF+Cohere"
        cache_name = f"cache_rerank_cohere_{args.cohere_model.replace('/', '_')}_n{len(all_cases)}.json"
    elif reranker_mode == "local":
        reranker = CrossEncoderReranker(
            model_name=cfg.retrieval.reranker_model,
            device=args.device,
        )
        rerank_label = "AskTAGO: RRF+Rerank"
        cache_name = f"cache_rerank_local_n{len(all_cases)}.json"
    else:
        reranker = None
        rerank_label = ""
        cache_name = ""

    # Warm-up (hors chronomètre) pour séparer cold-start et latence à chaud
    print(f"Warm-up des modèles (reranker={reranker_mode})...")
    _ = dense.search("capital social SARL Niger", top_k=1)
    if reranker is not None and reranker_mode == "local":
        warm_hits = _dense_only_retrieve(dense, "capital social SARL Niger", top_k=1)
        _ = reranker.rerank("capital social SARL Niger", warm_hits, top_k=1)

    systems: List[SOTASystemSummary] = []
    cache_path = None if (args.no_cache or not cache_name) else (eval_dir / cache_name)

    try:
        # 1. Baseline SOTA 1 : Mukazhanov et al. (2026) — Dense E5 seul, mono-passe, sans filtre
        s_dense = evaluate_retrieval_mode(
            mode_name="SOTA1: Dense E5 seul",
            cases=in_scope,
            retrieve_fn=lambda q, _f: _dense_only_retrieve(dense, q, top_k=args.top_k),
            k=args.top_k,
        )
        systems.append(
            SOTASystemSummary(
                mode_name="SOTA1: Dense E5 seul",
                citation="Mukazhanov et al. (2026)",
                ir_summary=s_dense,
                oos_count=len(oos_cases),
                notes=["Mono-passe, sans BM25, sans filtre de domaine, sans reranker."],
            )
        )

        # 2. Baseline SOTA 2 : Topić et al. (2026) — Chunking fixe 512/64 + BM25 (apples-to-apples vs BM25 hiérarchique)
        r_fixed_bm25 = HybridLegalRetriever(bm25_index=bm25_fixed, dense_index=None, reranker=None, final_top_k=args.top_k)
        s_fixed_bm25 = evaluate_retrieval_mode(
            mode_name="SOTA2: Fixed 512/64 (BM25)",
            cases=in_scope,
            retrieve_fn=lambda q, f: r_fixed_bm25.retrieve(q, filters=f, top_k=args.top_k, use_reranker=False),
            k=args.top_k,
        )
        systems.append(
            SOTASystemSummary(
                mode_name="SOTA2: Fixed 512/64 (BM25)",
                citation="Topić et al. (2026)",
                ir_summary=s_fixed_bm25,
                oos_count=len(oos_cases),
                notes=["Chunking fixe 512/64 sur 100 % du corpus (28 textes) en BM25 pour isoler le gain du chunking hiérarchique sans modifier qdrant_db/."],
            )
        )

        # 3. Ask TAGO — BM25 seul (chunking hiérarchique par article)
        r_bm25 = HybridLegalRetriever(bm25_index=bm25, dense_index=None, reranker=None, final_top_k=args.top_k)
        s_bm25 = evaluate_retrieval_mode(
            mode_name="AskTAGO: BM25 hiér.",
            cases=in_scope,
            retrieve_fn=lambda q, f: r_bm25.retrieve(q, filters=f, top_k=args.top_k, use_reranker=False),
            k=args.top_k,
        )
        systems.append(
            SOTASystemSummary(
                mode_name="AskTAGO: BM25 hiér.",
                citation="Ablation",
                ir_summary=s_bm25,
                oos_count=len(oos_cases),
            )
        )

        # 4. Ask TAGO — Hybride RRF (BM25 + Dense E5)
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
            mode_name="AskTAGO: Hybride RRF",
            cases=in_scope,
            retrieve_fn=lambda q, f: r_rrf.retrieve(q, filters=f, top_k=args.top_k, use_reranker=False),
            k=args.top_k,
        )
        systems.append(
            SOTASystemSummary(
                mode_name="AskTAGO: Hybride RRF",
                citation="Ablation",
                ir_summary=s_rrf,
                oos_count=len(oos_cases),
            )
        )

        # 5. Ask TAGO — Hybride RRF + Reranker (avec cache disque pour réutilisation par l'agent)
        if reranker is not None:
            r_full_raw = HybridLegalRetriever(
                bm25_index=bm25,
                dense_index=dense,
                reranker=reranker,
                bm25_top_k=cfg.retrieval.bm25_top_k,
                dense_top_k=cfg.retrieval.dense_top_k,
                rrf_k=cfg.retrieval.rrf_k,
                rrf_top_k=cfg.retrieval.rrf_top_k,
                final_top_k=cfg.agent.top_k_context,
            )
            r_full_cached = _CachingRetriever(r_full_raw, cache_path=cache_path)
            s_full = evaluate_retrieval_mode(
                mode_name=rerank_label,
                cases=in_scope,
                retrieve_fn=lambda q, f: r_full_cached.retrieve(q, filters=f, top_k=args.top_k, use_reranker=True),
                k=args.top_k,
            )
            systems.append(
                SOTASystemSummary(
                    mode_name=rerank_label,
                    citation=f"Ablation ({reranker_mode})",
                    ir_summary=s_full,
                    oos_count=len(oos_cases),
                )
            )
            agent_retriever = r_full_cached
            agent_use_rerank = True
        else:
            agent_retriever = r_rrf
            agent_use_rerank = False

        # 6. Ask TAGO — Agent complet (6 nœuds + TEC SQLite + Symbolic_Calc + ABSTAIN)
        llm_model = args.llm_model or ("gemini-3.5-flash" if args.llm_provider == "gemini" else cfg.agent.llm_model)
        llm_raw = build_llm_client(
            provider=args.llm_provider,
            model=llm_model,
            ollama_base_url=cfg.agent.ollama_base_url,
        )
        if args.llm_provider != "mock" and not args.no_cache:
            llm_cache = eval_dir / f"cache_llm_{args.llm_provider}_{llm_model.replace('/', '_')}.json"
            llm = _CachingLLMClient(llm_raw, llm_cache)
        else:
            llm = llm_raw
        agent = AskTagoAgent(
            retriever=agent_retriever,  # type: ignore[arg-type]
            llm_client=llm,
            tec_tool=tec_tool,
            max_retries=cfg.agent.max_retries,
            min_rerank_score=cfg.agent.min_rerank_score,
            top_k_context=args.top_k,
            temperature=cfg.agent.temperature,
            use_reranker=agent_use_rerank,
        )
        s_agent = _evaluate_agent(
            agent=agent,
            in_scope_cases=in_scope,
            oos_cases=oos_cases,
            mode_name=f"AskTAGO: Agent ({args.llm_provider})",
            k=args.top_k,
            mode_label_notes=[
                f"LLM={args.llm_provider}:{llm_model}",
                "Inclut TECTariffTool SQLite (Voie A), Symbolic_Calc et porte ABSTAIN.",
            ],
        )
        systems.append(s_agent)
    finally:
        dense.close()

    # Tests statistiques appariés (McNemar exact Hit@1 + Wilcoxon MRR@5)
    stat_tests: List[PairedStatTest] = [
        compute_paired_stats(s_dense, s_agent.ir_summary),
        compute_paired_stats(s_fixed_bm25, s_bm25),
    ]
    if reranker is not None:
        stat_tests.append(compute_paired_stats(s_rrf, s_full))

    report_payload = {
        "benchmark": str(golden_file),
        "n_in_scope": len(in_scope),
        "n_oos": len(oos_cases),
        "systems": [s.model_dump() for s in systems],
        "statistical_tests": [t.model_dump() for t in stat_tests],
    }
    report_path = eval_dir / "sota_comparison_report.json"
    report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    latex_table = render_ieee_sota_table(systems, stat_tests=stat_tests)
    latex_path = eval_dir / "ieee_sota_comparison_table.tex"
    latex_path.write_text(latex_table, encoding="utf-8")

    print(f"\n=== Comparaison SOTA (N_in={len(in_scope)}, N_OOS={len(oos_cases)}) ===")
    print(f"{'Système':<30} | {'Hit@1':>6} | {'Rec@5':>6} | {'MRR@5':>6} | {'nDCG@5':>6} | {'Abst':>5} | {'CitP':>5} | {'Lat(ms)':>8}")
    print("-" * 96)
    for s in systems:
        ir = s.ir_summary
        abst = f"{s.oos_abstention_rate:.2f}" if s.oos_abstention_rate is not None else "  -- "
        cit = f"{s.citation_precision_avg:.2f}" if s.citation_precision_avg is not None else "  -- "
        print(
            f"{s.mode_name:<30} | {ir.hit_at_1:>6.3f} | {ir.recall_at_5:>6.3f} | "
            f"{ir.mrr_at_5:>6.3f} | {ir.ndcg_at_5:>6.3f} | {abst:>5} | {cit:>5} | {ir.avg_latency_ms:>8.1f}"
        )

    print("\n=== Tests statistiques appariés (McNemar exact Hit@1 / Wilcoxon MRR@5) ===")
    for t in stat_tests:
        sig = "SIGNIF (p<0.05)" if t.significant_at_005 else "n.s."
        print(
            f"  {t.system_name} vs {t.baseline_name} (n={t.n_pairs}): "
            f"McNemar b={t.mcnemar_b}, c={t.mcnemar_c}, p={t.mcnemar_p_value:.4f} | "
            f"Wilcoxon p={t.wilcoxon_p_value:.4f} [{sig}]"
        )
    print(f"\nRapport JSON  : {report_path}")
    print(f"Tableau LaTeX : {latex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
