"""Constructors that connect the real components from Settings."""

from __future__ import annotations

from compliance_qa.answer import QAService
from compliance_qa.config import Settings
from compliance_qa.embed import FastEmbedEmbedder
from compliance_qa.llm import make_llm
from compliance_qa.rerank import FastEmbedReranker
from compliance_qa.retrieve import HybridRetriever, validate_mode
from compliance_qa.rewrite import QueryRewriter
from compliance_qa.store import PgStore


def build_embedder(settings: Settings) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(settings.embed_model, cache_dir=settings.model_cache_dir)


def build_reranker(settings: Settings) -> FastEmbedReranker | None:
    if settings.rerank_model == "":
        return None
    return FastEmbedReranker(settings.rerank_model, cache_dir=settings.model_cache_dir)


def build_store(settings: Settings, dim: int) -> PgStore:
    return PgStore(settings.database_url, dim)


def build_retriever(settings: Settings) -> HybridRetriever:
    """The rewriter is always attached; only `multi_query_rerank` searches call it."""
    embedder = build_embedder(settings)
    return HybridRetriever(
        build_store(settings, embedder.dim),
        embedder,
        build_reranker(settings),
        rewriter=QueryRewriter(make_llm(settings, timeout_s=settings.rewrite_timeout_s)),
    )


def build_service(settings: Settings) -> QAService:
    validate_mode(settings.retrieval_mode)  # fail before loading models or connecting
    return QAService(
        build_retriever(settings),
        make_llm(settings),
        top_k=settings.top_k,
        mode=settings.retrieval_mode,
    )
