"""Moteur de recherche hybride : BM25 + Dense Qdrant + Fusion RRF + Cross-Encoder Reranking."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from ask_tago.chunking.schemas import LegalChunk
from ask_tago.retrieval.schemas import RetrievalFilters, RetrievedChunk


class SearchBackend(Protocol):
    def search(
        self,
        query: str,
        top_k: int = 40,
        filters: Optional[RetrievalFilters] = None,
    ) -> List[Tuple[LegalChunk, float]]: ...


def reciprocal_rank_fusion(
    bm25_hits: Sequence[Tuple[LegalChunk, float]],
    dense_hits: Sequence[Tuple[LegalChunk, float]],
    rrf_k: int = 60,
    top_k: int = 20,
) -> List[RetrievedChunk]:
    """Fusionne les classements BM25 et Dense par Reciprocal Rank Fusion (RRF)."""
    by_id: Dict[str, RetrievedChunk] = {}

    for rank, (chunk, _score) in enumerate(bm25_hits, start=1):
        rrf_contrib = 1.0 / (rrf_k + rank)
        by_id[chunk.chunk_id] = RetrievedChunk(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            domain=chunk.domain,
            jurisdiction=chunk.jurisdiction,
            document_title=chunk.document_title,
            effective_year=chunk.effective_year,
            hierarchy_path=chunk.hierarchy_path,
            article_id=chunk.article_id,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            chunk_type=chunk.chunk_type,
            text=chunk.text,
            bm25_rank=rank,
            dense_rank=None,
            rrf_score=rrf_contrib,
            final_score=rrf_contrib,
        )

    for rank, (chunk, _score) in enumerate(dense_hits, start=1):
        rrf_contrib = 1.0 / (rrf_k + rank)
        if chunk.chunk_id in by_id:
            existing = by_id[chunk.chunk_id]
            existing.dense_rank = rank
            existing.rrf_score += rrf_contrib
            existing.final_score = existing.rrf_score
        else:
            by_id[chunk.chunk_id] = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                domain=chunk.domain,
                jurisdiction=chunk.jurisdiction,
                document_title=chunk.document_title,
                effective_year=chunk.effective_year,
                hierarchy_path=chunk.hierarchy_path,
                article_id=chunk.article_id,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                chunk_type=chunk.chunk_type,
                text=chunk.text,
                bm25_rank=None,
                dense_rank=rank,
                rrf_score=rrf_contrib,
                final_score=rrf_contrib,
            )

    fused = sorted(by_id.values(), key=lambda c: c.rrf_score, reverse=True)
    return fused[:top_k]


class CrossEncoderReranker:
    """Re-classement neuronal haute précision (BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        score_fn: Optional[Callable[[str, Sequence[str]], List[float]]] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._score_fn = score_fn
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            kwargs = {"device": self.device} if self.device else {}
            self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int = 8) -> List[RetrievedChunk]:
        if not candidates:
            return []
        texts = [c.text for c in candidates]
        if self._score_fn is not None:
            scores = self._score_fn(query, texts)
        else:
            model = self._get_model()
            pairs = [(query, t) for t in texts]
            raw_scores = model.predict(pairs)
            scores = [float(s) for s in raw_scores]

        for cand, score in zip(candidates, scores):
            cand.rerank_score = round(float(score), 6)
            cand.final_score = cand.rerank_score

        reranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)
        return reranked[:top_k]


class CohereReranker:
    """Re-classement neuronal via l'API Cohere Rerank v2 (ex. rerank-v3.5)."""

    def __init__(
        self,
        model_name: str = "rerank-v3.5",
        api_key: Optional[str] = None,
        base_url: str = "https://api.cohere.com/v2/rerank",
        max_retries: int = 6,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key or os.getenv("COHERE_API_KEY")
        self.base_url = base_url
        self.max_retries = max_retries
        if not self.api_key:
            raise ValueError("Variable d'environnement COHERE_API_KEY manquante pour CohereReranker.")

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int = 8) -> List[RetrievedChunk]:
        if not candidates:
            return []
        import httpx

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": [c.text for c in candidates],
            "top_n": len(candidates),
        }

        data: Dict[str, Any] = {}
        with httpx.Client(timeout=60.0) as client:
            for attempt in range(self.max_retries + 1):
                resp = client.post(self.base_url, headers=headers, json=payload)
                if resp.status_code in (429, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = resp.headers.get("retry-after")
                    wait_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(30.0, 6.5 * (attempt + 1))
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                data = resp.json()
                break

        scores_by_idx = {
            int(item["index"]): float(item["relevance_score"])
            for item in data.get("results", [])
        }
        for idx, cand in enumerate(candidates):
            score = scores_by_idx.get(idx, 0.0)
            cand.rerank_score = round(score, 6)
            cand.final_score = cand.rerank_score

        reranked = sorted(candidates, key=lambda c: c.final_score, reverse=True)
        return reranked[:top_k]


class HybridLegalRetriever:
    """Orchestrateur Phase 3 : BM25 + Qdrant Dense -> RRF -> Cross-Encoder."""

    def __init__(
        self,
        bm25_index: SearchBackend,
        dense_index: Optional[SearchBackend] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        bm25_top_k: int = 40,
        dense_top_k: int = 40,
        rrf_k: int = 60,
        rrf_top_k: int = 20,
        final_top_k: int = 8,
    ) -> None:
        self.bm25_index = bm25_index
        self.dense_index = dense_index
        self.reranker = reranker
        self.bm25_top_k = bm25_top_k
        self.dense_top_k = dense_top_k
        self.rrf_k = rrf_k
        self.rrf_top_k = rrf_top_k
        self.final_top_k = final_top_k

    def retrieve(
        self,
        query: str,
        filters: Optional[RetrievalFilters] = None,
        top_k: Optional[int] = None,
        use_reranker: bool = True,
    ) -> List[RetrievedChunk]:
        k_final = top_k or self.final_top_k
        bm25_hits = self.bm25_index.search(query, top_k=self.bm25_top_k, filters=filters)
        dense_hits = (
            self.dense_index.search(query, top_k=self.dense_top_k, filters=filters)
            if self.dense_index is not None
            else []
        )

        fused = reciprocal_rank_fusion(
            bm25_hits=bm25_hits,
            dense_hits=dense_hits,
            rrf_k=self.rrf_k,
            top_k=max(self.rrf_top_k, k_final),
        )

        if use_reranker and self.reranker is not None:
            return self.reranker.rerank(query, fused, top_k=k_final)

        return fused[:k_final]
