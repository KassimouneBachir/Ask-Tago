"""Index vectoriel dense local (Qdrant persistant sur disque + SentenceTransformers)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

from tqdm import tqdm

from ask_tago.chunking.schemas import LegalChunk
from ask_tago.retrieval.schemas import RetrievalFilters

UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Convertit un chunk_id textuel en UUIDv5 déterministe pour Qdrant."""
    return str(uuid.uuid5(UUID_NAMESPACE, chunk_id))


def _uses_e5_prefix(model_name: str) -> bool:
    return "e5" in model_name.lower()


class DenseVectorIndex:
    """Gestionnaire d'indexation et de recherche vectorielle dense via Qdrant local."""

    def __init__(
        self,
        qdrant_path: Path,
        collection_name: str = "ask_tago_legal_v1",
        embedding_model: str = "intfloat/multilingual-e5-base",
        device: Optional[str] = None,
        embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
    ) -> None:
        self.qdrant_path = Path(qdrant_path)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.device = device
        self._embed_fn = embed_fn
        self._st_model: Any = None
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            self.qdrant_path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self.qdrant_path))
        return self._client

    def _get_embedder(self) -> Any:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {"device": self.device} if self.device else {}
            self._st_model = SentenceTransformer(self.embedding_model, **kwargs)
        return self._st_model

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        formatted = [f"passage: {t}" for t in texts] if _uses_e5_prefix(self.embedding_model) else list(texts)
        if self._embed_fn is not None:
            return self._embed_fn(formatted)
        model = self._get_embedder()
        vectors = model.encode(
            formatted,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def encode_query(self, query: str) -> List[float]:
        formatted = f"query: {query}" if _uses_e5_prefix(self.embedding_model) else query
        if self._embed_fn is not None:
            return self._embed_fn([formatted])[0]
        model = self._get_embedder()
        vec = model.encode([formatted], normalize_embeddings=True, show_progress_bar=False)
        return vec[0].tolist()

    def build(self, chunks: List[LegalChunk], batch_size: int = 32, recreate: bool = True) -> int:
        """Indexe tous les chunks dans Qdrant local et retourne la dimension des vecteurs."""
        from qdrant_client.models import Distance, PointStruct, VectorParams

        if not chunks:
            return 0

        client = self._get_client()
        sample_vec = self.encode_passages([chunks[0].text], batch_size=1)[0]
        vector_dim = len(sample_vec)

        if recreate and client.collection_exists(self.collection_name):
            client.delete_collection(self.collection_name)

        if not client.collection_exists(self.collection_name):
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )

        for start in tqdm(range(0, len(chunks), batch_size), desc="Indexation Qdrant"):
            batch = chunks[start : start + batch_size]
            vectors = self.encode_passages([c.text for c in batch], batch_size=batch_size)
            points = [
                PointStruct(
                    id=chunk_id_to_uuid(chunk.chunk_id),
                    vector=vec,
                    payload=chunk.model_dump(),
                )
                for chunk, vec in zip(batch, vectors)
            ]
            client.upsert(collection_name=self.collection_name, points=points)

        return vector_dim

    def search(
        self,
        query: str,
        top_k: int = 40,
        filters: Optional[RetrievalFilters] = None,
    ) -> List[Tuple[LegalChunk, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue, Range

        client = self._get_client()
        q_vec = self.encode_query(query)

        must_conditions = []
        if filters:
            if filters.domain:
                must_conditions.append(FieldCondition(key="domain", match=MatchValue(value=filters.domain)))
            if filters.jurisdiction:
                must_conditions.append(
                    FieldCondition(key="jurisdiction", match=MatchValue(value=filters.jurisdiction))
                )
            if filters.chunk_type:
                must_conditions.append(
                    FieldCondition(key="chunk_type", match=MatchValue(value=filters.chunk_type))
                )
            if filters.effective_year_min is not None:
                must_conditions.append(
                    FieldCondition(key="effective_year", range=Range(gte=filters.effective_year_min))
                )

        q_filter = Filter(must=must_conditions) if must_conditions else None
        response = client.query_points(
            collection_name=self.collection_name,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )

        hits: List[Tuple[LegalChunk, float]] = []
        for point in response.points:
            if not point.payload:
                continue
            chunk = LegalChunk.model_validate(point.payload)
            hits.append((chunk, float(point.score)))
        return hits

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
