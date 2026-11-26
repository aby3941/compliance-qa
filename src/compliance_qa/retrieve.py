"""Hybrid retrieval: vector + keyword search fused with RRF, then optional cross-encoder rerank.

`multi_query_rerank` also searches with LLM rewrites of the question and fuses every list.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, Protocol, get_args

from compliance_qa.embed import Embedder
from compliance_qa.models import Chunk, Hit
from compliance_qa.rerank import Reranker

if TYPE_CHECKING:
    from compliance_qa.rewrite import QueryRewriter

Mode = Literal["vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank"]
MODES: tuple[str, ...] = get_args(Mode)
_RERANKED_MODES = frozenset({"hybrid_rerank", "multi_query_rerank"})


def validate_mode(mode: str) -> None:
    """Raise ValueError unless `mode` is one of MODES."""
    if mode not in MODES:
        raise ValueError(f"Unknown search mode {mode!r}; expected one of {', '.join(MODES)}")


class SearchStore(Protocol):
    def vector_search(
        self, embedding: Sequence[float], k: int, regulation: str | None = None
    ) -> list[tuple[Chunk, float]]: ...

    def keyword_search(
        self, query: str, k: int, regulation: str | None = None
    ) -> list[tuple[Chunk, float]]: ...


class Retriever(Protocol):
    def search(
        self, query: str, k: int = 8, regulation: str | None = None, mode: str = "hybrid_rerank"
    ) -> list[Hit]: ...


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: each id scores sum(1 / (k + rank)); sorted by (-score, id)."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridRetriever:
    def __init__(
        self,
        store: SearchStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 30,
        rrf_k: int = 60,
        rewriter: QueryRewriter | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.rewriter = rewriter
        # One retriever serves concurrent API requests from a thread pool, so `last_queries` is
        # kept per thread: each request logs its own rewrites, never another request's.
        self._last = threading.local()

    @property
    def last_queries(self) -> list[str]:
        """This thread's last multi_query_rerank queries: the original, then the rewrites."""
        return getattr(self._last, "queries", [])

    @last_queries.setter
    def last_queries(self, queries: list[str]) -> None:
        self._last.queries = queries

    def search(
        self,
        query: str,
        k: int = 8,
        regulation: str | None = None,
        mode: str = "hybrid_rerank",
    ) -> list[Hit]:
        validate_mode(mode)
        query = query.strip()
        if not query:
            return []
        if mode == "vector":
            hits = self._vector(query, regulation)
        elif mode == "keyword":
            hits = self._keyword(query, regulation)
        else:
            queries = [query]
            if mode == "multi_query_rerank":
                queries += self.rewriter.rewrite(query) if self.rewriter is not None else []
                self.last_queries = queries
            hits = self._fuse(queries, regulation)
            if mode in _RERANKED_MODES and self.reranker is not None:
                hits = self._rerank(query, hits)  # always against the original question
        return hits[:k]

    def _vector(self, query: str, regulation: str | None) -> list[Hit]:
        results = self.store.vector_search(
            self.embedder.embed_query(query), self.candidates, regulation
        )
        return [
            Hit(chunk=chunk, score=score, vector_rank=rank)
            for rank, (chunk, score) in enumerate(results, start=1)
        ]

    def _keyword(self, query: str, regulation: str | None) -> list[Hit]:
        results = self.store.keyword_search(query, self.candidates, regulation)
        return [
            Hit(chunk=chunk, score=score, keyword_rank=rank)
            for rank, (chunk, score) in enumerate(results, start=1)
        ]

    def _fuse(self, queries: list[str], regulation: str | None) -> list[Hit]:
        """RRF over a vector and a keyword list per query, in query order; keeps `candidates`.

        `vector_rank` / `keyword_rank` on the hits refer to the first (original) query's lists.
        """
        lists = [
            hits
            for query in queries
            for hits in (self._vector(query, regulation), self._keyword(query, regulation))
        ]
        chunks = {hit.chunk.id: hit.chunk for hits in lists for hit in hits}
        vector_ranks = {hit.chunk.id: hit.vector_rank for hit in lists[0]}
        keyword_ranks = {hit.chunk.id: hit.keyword_rank for hit in lists[1]}
        fused = rrf_fuse([[hit.chunk.id for hit in hits] for hits in lists], k=self.rrf_k)
        return [
            Hit(
                chunk=chunks[chunk_id],
                score=score,
                vector_rank=vector_ranks.get(chunk_id),
                keyword_rank=keyword_ranks.get(chunk_id),
            )
            for chunk_id, score in fused[: self.candidates]
        ]

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        scores = self.reranker.rerank(query, [hit.chunk.search_text for hit in hits])
        reranked = [
            Hit(
                chunk=hit.chunk,
                score=score,
                vector_rank=hit.vector_rank,
                keyword_rank=hit.keyword_rank,
                rerank_score=score,
            )
            for hit, score in zip(hits, scores, strict=True)
        ]
        # sorted() is stable, so equal scores keep the fused (RRF) order.
        return sorted(reranked, key=lambda hit: -hit.score)
