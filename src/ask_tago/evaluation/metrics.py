"""Métriques IR rigoureuses (Recall@k, MRR@k, nDCG@k, Latence) et export tableau LaTeX IEEE."""

from __future__ import annotations

import math
import time
from typing import Callable, List, Optional

from pydantic import BaseModel, Field

from ask_tago.retrieval.bm25_index import fold_accents
from ask_tago.retrieval.schemas import RetrievalFilters, RetrievedChunk


class EvalCase(BaseModel):
    """Cas de test du jeu d'évaluation Golden Niger (N=40 : 35 in-scope + 5 hors-périmètre)."""

    id: str
    question: str
    domain: Optional[str] = None
    expected_doc_substrings: List[str] = Field(default_factory=list)
    expected_keywords: List[str] = Field(default_factory=list)
    category: str = "standard"  # standard | tariff_tool | conflict | multi_domain | exact_article | out_of_scope
    out_of_scope: bool = False


class CaseResult(BaseModel):
    case_id: str
    hit_at_1: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    top_doc_title: str = ""
    latency_ms: float = 0.0


class AblationSummary(BaseModel):
    mode_name: str
    num_cases: int
    hit_at_1: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    avg_latency_ms: float
    per_case: List[CaseResult] = Field(default_factory=list)


def is_chunk_relevant(chunk: RetrievedChunk, case: EvalCase) -> bool:
    """Vérifie si un chunk correspond au document attendu et contient au moins un mot-clé clé."""
    title_norm = fold_accents(f"{chunk.document_title} {chunk.doc_id}").lower()
    text_norm = fold_accents(chunk.text).lower()

    doc_ok = True
    if case.expected_doc_substrings:
        doc_ok = any(fold_accents(sub).lower() in title_norm for sub in case.expected_doc_substrings)

    kw_ok = True
    if case.expected_keywords:
        kw_ok = any(fold_accents(kw).lower() in text_norm for kw in case.expected_keywords)

    return doc_ok and kw_ok


def compute_ndcg_at_k(relevances: List[int], k: int = 5) -> float:
    rels = relevances[:k]
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))
    ideal = sorted(rels, reverse=True)
    idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_retrieval_mode(
    mode_name: str,
    cases: List[EvalCase],
    retrieve_fn: Callable[[str, Optional[RetrievalFilters]], List[RetrievedChunk]],
    k: int = 5,
) -> AblationSummary:
    """Exécute un mode de recherche sur tous les cas Golden et agrège les métriques."""
    results: List[CaseResult] = []
    for case in cases:
        filters = RetrievalFilters(domain=case.domain) if case.domain else None
        t0 = time.perf_counter()
        hits = retrieve_fn(case.question, filters)[:k]
        dt_ms = (time.perf_counter() - t0) * 1000.0

        rels = [1 if is_chunk_relevant(h, case) else 0 for h in hits]
        hit1 = float(rels[0]) if rels else 0.0
        rec_k = 1.0 if any(rels) else 0.0
        mrr = 0.0
        for rank, rel in enumerate(rels, start=1):
            if rel == 1:
                mrr = 1.0 / rank
                break
        ndcg = compute_ndcg_at_k(rels, k=k)
        top_title = hits[0].document_title if hits else ""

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

    n = max(1, len(results))
    return AblationSummary(
        mode_name=mode_name,
        num_cases=len(results),
        hit_at_1=round(sum(r.hit_at_1 for r in results) / n, 4),
        recall_at_5=round(sum(r.recall_at_5 for r in results) / n, 4),
        mrr_at_5=round(sum(r.mrr_at_5 for r in results) / n, 4),
        ndcg_at_5=round(sum(r.ndcg_at_5 for r in results) / n, 4),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 1),
        per_case=results,
    )


def render_ieee_latex_table(summaries: List[AblationSummary]) -> str:
    """Génère un tableau LaTeX prêt à coller dans la Section V de l'article IEEE."""
    n_cases = summaries[0].num_cases if summaries else 0
    lines = [
        r"\begin{table}[htbp]",
        rf"\caption{{Étude d'ablation du moteur de recherche sur le benchmark Golden Niger ($N={n_cases}$)}}",
        r"\label{tab:ablation_retrieval}",
        r"\centering",
        r"\begin{tabular}{lccccc}",
        r"\hline",
        r"\textbf{Configuration} & \textbf{Hit@1} & \textbf{Recall@5} & \textbf{MRR@5} & \textbf{nDCG@5} & \textbf{Lat. (ms)} \\",
        r"\hline",
    ]
    for s in summaries:
        lines.append(
            f"{s.mode_name} & {s.hit_at_1:.3f} & {s.recall_at_5:.3f} & "
            f"{s.mrr_at_5:.3f} & {s.ndcg_at_5:.3f} & {s.avg_latency_ms:.0f} \\\\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"
