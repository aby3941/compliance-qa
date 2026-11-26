"""Cross-encoder reranking of retrieved candidates (fastembed, ONNX, runs locally)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker(Protocol):
    def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...


class FastEmbedReranker:
    """Scores (query, text) pairs with a cross-encoder. Loads on first use."""

    def __init__(
        self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir: str | None = None
    ):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: TextCrossEncoder | None = None

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(score) for score in self._get_model().rerank(query, list(texts))]

    def _get_model(self) -> TextCrossEncoder:
        if self._model is None:
            self._model = TextCrossEncoder(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model
