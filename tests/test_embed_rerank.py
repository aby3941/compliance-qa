"""§4 embed.py and §5 rerank.py with the fastembed classes replaced by fakes (no downloads)."""

from __future__ import annotations

import numpy as np
import pytest
from compliance_qa.embed import FastEmbedEmbedder
from compliance_qa.rerank import FastEmbedReranker

from compliance_qa import embed, rerank


def _vector(text: str, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[len(text) % dim] = 1.0
    vec[0] += 0.5
    return vec


@pytest.fixture
def fake_text_embedding(monkeypatch):
    import fastembed
    import fastembed.text
    import fastembed.text.text_embedding
    from fastembed import TextEmbedding

    class FakeTextEmbedding(TextEmbedding):
        instances: list[FakeTextEmbedding] = []

        def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir=None, **kwargs):
            # deliberately does NOT call super().__init__ (that would download the model)
            self.model_name = model_name
            self.cache_dir = cache_dir
            self.kwargs = kwargs
            self._embedding_size = None
            self.passage_calls: list[list[str]] = []
            self.query_calls: list[list[str]] = []
            self.embed_calls = 0
            FakeTextEmbedding.instances.append(self)

        @property
        def dim(self) -> int:
            return TextEmbedding.get_embedding_size(self.model_name)

        def passage_embed(self, texts, **kwargs):
            texts = [texts] if isinstance(texts, str) else list(texts)
            self.passage_calls.append(texts)
            for t in texts:
                yield _vector("passage:" + t, self.dim)

        def query_embed(self, query, **kwargs):
            queries = [query] if isinstance(query, str) else list(query)
            self.query_calls.append(queries)
            for q in queries:
                yield _vector("query:" + q, self.dim)

        def embed(self, *args, **kwargs):  # must not be used: bge needs query/passage variants
            self.embed_calls += 1
            raise AssertionError("use passage_embed / query_embed, not embed")

    FakeTextEmbedding.instances = []
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(fastembed.text, "TextEmbedding", FakeTextEmbedding, raising=False)
    monkeypatch.setattr(fastembed.text.text_embedding, "TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(embed, "TextEmbedding", FakeTextEmbedding, raising=False)
    return FakeTextEmbedding


@pytest.fixture
def fake_cross_encoder(monkeypatch):
    import fastembed.rerank.cross_encoder as ce
    import fastembed.rerank.cross_encoder.text_cross_encoder as tce

    class FakeTextCrossEncoder(ce.TextCrossEncoder):
        instances: list[FakeTextCrossEncoder] = []

        def __init__(self, model_name: str, cache_dir=None, **kwargs):
            self.model_name = model_name
            self.cache_dir = cache_dir
            self.calls: list[tuple[str, list[str]]] = []
            FakeTextCrossEncoder.instances.append(self)

        def rerank(self, query, documents, batch_size: int = 64, **kwargs):
            docs = list(documents)
            self.calls.append((query, docs))
            for d in docs:
                yield float(len(d)) / 10.0

        def rerank_pairs(self, pairs, batch_size: int = 64, **kwargs):
            pairs = list(pairs)
            for q, d in pairs:
                self.calls.append((q, [d]))
                yield float(len(d)) / 10.0

    FakeTextCrossEncoder.instances = []
    monkeypatch.setattr(ce, "TextCrossEncoder", FakeTextCrossEncoder)
    monkeypatch.setattr(tce, "TextCrossEncoder", FakeTextCrossEncoder)
    monkeypatch.setattr(rerank, "TextCrossEncoder", FakeTextCrossEncoder, raising=False)
    return FakeTextCrossEncoder


# --------------------------------------------------------------------------------------
# FastEmbedEmbedder
# --------------------------------------------------------------------------------------


def test_embedder_construction_does_not_load_model(fake_text_embedding):
    FastEmbedEmbedder()
    FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache_dir="/tmp/models")
    assert fake_text_embedding.instances == []


def test_embedder_default_dim_is_384(fake_text_embedding):
    assert FastEmbedEmbedder().dim == 384


def test_embed_query_uses_query_embed_and_returns_plain_floats(fake_text_embedding):
    emb = FastEmbedEmbedder()
    vec = emb.embed_query("Can a customer make us delete their data?")

    assert len(fake_text_embedding.instances) == 1
    model = fake_text_embedding.instances[0]
    assert model.model_name == "BAAI/bge-small-en-v1.5"
    assert model.query_calls == [["Can a customer make us delete their data?"]]
    assert model.passage_calls == []
    assert type(vec) is list
    assert len(vec) == 384
    assert all(type(x) is float for x in vec)
    expected = _vector("query:Can a customer make us delete their data?", 384)
    assert vec == pytest.approx(expected.tolist())


def test_embed_documents_uses_passage_embed_and_returns_plain_lists(fake_text_embedding):
    emb = FastEmbedEmbedder()
    texts = [
        "GDPR Art. 17(1) Right to erasure\n1. The data subject…",
        "AI Act Recital 1\nThe purpose…",
    ]
    vecs = emb.embed_documents(texts)

    model = fake_text_embedding.instances[0]
    assert [t for call in model.passage_calls for t in call] == texts
    assert model.query_calls == []
    assert type(vecs) is list and len(vecs) == 2
    for text, vec in zip(texts, vecs, strict=True):
        assert type(vec) is list
        assert all(type(x) is float for x in vec)
        assert vec == pytest.approx(_vector("passage:" + text, 384).tolist())


def test_embedder_loads_model_once_and_passes_name_and_cache_dir(fake_text_embedding):
    emb = FastEmbedEmbedder("BAAI/bge-base-en-v1.5", cache_dir="/tmp/fe-cache")
    emb.embed_query("one")
    emb.embed_query("two")
    emb.embed_documents(["three"])
    assert len(fake_text_embedding.instances) == 1
    model = fake_text_embedding.instances[0]
    assert model.model_name == "BAAI/bge-base-en-v1.5"
    assert model.cache_dir == "/tmp/fe-cache"
    assert len(emb.embed_query("four")) == 768


# --------------------------------------------------------------------------------------
# FastEmbedReranker
# --------------------------------------------------------------------------------------


def test_reranker_construction_does_not_load_model(fake_cross_encoder):
    FastEmbedReranker()
    FastEmbedReranker("Xenova/ms-marco-MiniLM-L-12-v2", cache_dir="/tmp/models")
    assert fake_cross_encoder.instances == []


def test_reranker_empty_input_returns_empty_without_loading(fake_cross_encoder):
    r = FastEmbedReranker()
    assert r.rerank("anything", []) == []
    assert fake_cross_encoder.instances == []


def test_reranker_scores_one_per_text_in_order(fake_cross_encoder):
    r = FastEmbedReranker()
    texts = ["aa", "aaaaaa", "a"]
    scores = r.rerank("right to erasure", texts)

    assert len(fake_cross_encoder.instances) == 1
    model = fake_cross_encoder.instances[0]
    assert model.model_name == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert [d for _, docs in model.calls for d in docs] == texts
    assert {q for q, _ in model.calls} == {"right to erasure"}
    assert isinstance(scores, list)
    assert scores == pytest.approx([0.2, 0.6, 0.1])


def test_reranker_loads_once_with_name_and_cache_dir(fake_cross_encoder):
    r = FastEmbedReranker("Xenova/ms-marco-MiniLM-L-12-v2", cache_dir="/tmp/fe-cache")
    r.rerank("q", ["x"])
    r.rerank("q", ["y", "z"])
    assert len(fake_cross_encoder.instances) == 1
    model = fake_cross_encoder.instances[0]
    assert model.model_name == "Xenova/ms-marco-MiniLM-L-12-v2"
    assert model.cache_dir == "/tmp/fe-cache"
