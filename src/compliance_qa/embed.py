"""Text embeddings for passages and queries (fastembed, ONNX, runs locally)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from fastembed import TextEmbedding


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """bge-style embedder: passages and queries are embedded differently. Loads on first use."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.dim: int = TextEmbedding.get_embedding_size(model_name)
        self._model: TextEmbedding | None = None

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._get_model().passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._get_model().query_embed(text))).tolist()

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model
