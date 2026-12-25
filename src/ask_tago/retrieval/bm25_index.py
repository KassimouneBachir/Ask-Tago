"""Index lexical BM25 spécialisé pour le droit francophone (OHADA, Niger, UEMOA, codes SH)."""

from __future__ import annotations

import math
import pickle
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ask_tago.chunking.schemas import LegalChunk
from ask_tago.retrieval.schemas import RetrievalFilters

try:
    from rank_bm25 import BM25Okapi as _RankBM25Okapi
except ImportError:  # pragma: no cover
    _RankBM25Okapi = None

# Mots vides français courants (les sigles juridiques/fiscaux courts sont volontairement conservés)
FRENCH_STOPWORDS = frozenset(
    {
        "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle",
        "en", "et", "eux", "il", "ils", "je", "la", "le", "les", "leur",
        "lui", "ma", "mais", "me", "meme", "mes", "moi", "mon", "ne", "nos",
        "notre", "nous", "on", "ou", "par", "pas", "pour", "qu", "que", "qui",
        "sa", "se", "ses", "son", "sur", "ta", "te", "tes", "toi", "ton",
        "tu", "un", "une", "vos", "votre", "vous", "d", "l", "n", "s", "c",
        "est", "sont", "etre", "avoir", "tout", "tous", "toute", "toutes",
        "plus", "moins", "comme", "dont", "afin", "ainsi", "entre", "selon",
    }
)

# Capture les codes SH (84.29, 8429.52.00.00), références de lois (2025-44), et mots alphanumériques
LEGAL_TOKEN_RE = re.compile(r"\d{2,4}(?:\.\d{2}){1,3}|\d{4}-\d{1,4}|[a-z0-9]+")


def fold_accents(text: str) -> str:
    """Supprime les diacritiques Unicode (utile pour requêtes sans accents et OCR)."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def tokenize_legal_fr(text: str) -> List[str]:
    """Tokenise un texte juridique en préservant les codes SH, numéros d'articles et sigles."""
    normalized = fold_accents(text).lower()
    raw_tokens = LEGAL_TOKEN_RE.findall(normalized)
    return [tok for tok in raw_tokens if tok not in FRENCH_STOPWORDS and len(tok) >= 2]


class _FallbackBM25Okapi:
    """Implémentation BM25Okapi pure-Python si rank-bm25 n'est pas installé."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_freqs: List[Dict[str, int]] = []
        self.doc_len: List[int] = []
        df: Counter[str] = Counter()
        for doc in corpus:
            self.doc_len.append(len(doc))
            freqs = Counter(doc)
            self.doc_freqs.append(dict(freqs))
            for term in freqs:
                df[term] += 1
        self.avgdl = sum(self.doc_len) / max(1, self.corpus_size)
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)

    def get_scores(self, query: Sequence[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        for q in query:
            idf = self.idf.get(q)
            if idf is None:
                continue
            for idx, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(q, 0)
                if tf == 0:
                    continue
                dl = self.doc_len[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self.avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


def _matches_filters(chunk: LegalChunk, filters: Optional[RetrievalFilters]) -> bool:
    if filters is None:
        return True
    if filters.domain and chunk.domain != filters.domain:
        return False
    if filters.jurisdiction and chunk.jurisdiction.lower() != filters.jurisdiction.lower():
        return False
    if filters.effective_year_min is not None:
        if chunk.effective_year is None or chunk.effective_year < filters.effective_year_min:
            return False
    if filters.chunk_type and chunk.chunk_type != filters.chunk_type:
        return False
    return True


class LegalBM25Index:
    """Index BM25 persistant avec filtrage de métadonnées juridiques."""

    def __init__(self, chunks: List[LegalChunk]) -> None:
        self.chunks = chunks
        tokenized_corpus = [tokenize_legal_fr(c.text) for c in chunks]
        bm25_cls = _RankBM25Okapi if _RankBM25Okapi is not None else _FallbackBM25Okapi
        self._bm25 = bm25_cls(tokenized_corpus) if tokenized_corpus else None

    def search(
        self,
        query: str,
        top_k: int = 40,
        filters: Optional[RetrievalFilters] = None,
    ) -> List[Tuple[LegalChunk, float]]:
        q_tokens = tokenize_legal_fr(query)
        if not q_tokens or not self.chunks:
            return []
        scores = self._bm25.get_scores(q_tokens)
        scored: List[Tuple[int, float]] = []
        for idx, score in enumerate(scores):
            val = float(score)
            if val <= 0.0:
                continue
            if _matches_filters(self.chunks[idx], filters):
                scored.append((idx, val))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(self.chunks[idx], score) for idx, score in scored[:top_k]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "LegalBM25Index":
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Fichier BM25 invalide : {path}")
        return obj
