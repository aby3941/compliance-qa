"""Shared fixtures and fakes for the compliance-qa test suite.

Project modules are imported lazily (inside functions) so that a missing module only
fails the tests that need it, not the whole collection.
"""

from __future__ import annotations

import itertools
import os
import secrets
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

TESTS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = TESTS_DIR / "fixtures"
PROJECT_ROOT = TESTS_DIR.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

GDPR_FIXTURE = FIXTURES_DIR / "gdpr_excerpt.xhtml"
AI_ACT_FIXTURE = FIXTURES_DIR / "ai_act_excerpt.xhtml"

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://cqa:cqa@localhost:5433/cqa")

EURLEX = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:"
CELEX_BY_KEY = {"GDPR": "32016R0679", "AI_ACT": "32024R1689"}


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def gdpr_xhtml() -> bytes:
    return GDPR_FIXTURE.read_bytes()


@pytest.fixture(scope="session")
def ai_act_xhtml() -> bytes:
    return AI_ACT_FIXTURE.read_bytes()


# --------------------------------------------------------------------------------------
# Chunk / Hit builders
# --------------------------------------------------------------------------------------


def _make_chunk(
    id: str,
    ref: str,
    *,
    text: str | None = None,
    title: str = "",
    regulation: str | None = None,
    kind: str | None = None,
    url: str | None = None,
):
    from compliance_qa.models import Chunk

    regulation = regulation or id.split(":")[0]
    anchor = id.split(":")[1]
    if kind is None:
        kind = (
            "recital"
            if anchor.startswith("rct_")
            else "annex"
            if anchor.startswith("anx_")
            else "article"
        )
    if text is None:
        text = f"Body text of {ref}."
    if url is None:
        url = f"{EURLEX}{CELEX_BY_KEY.get(regulation, '32016R0679')}#{anchor}"
    return Chunk(id=id, regulation=regulation, kind=kind, ref=ref, title=title, text=text, url=url)


def _make_hit(chunk, score: float = 0.5, **kwargs):
    from compliance_qa.models import Hit

    return Hit(chunk=chunk, score=score, **kwargs)


@pytest.fixture
def make_chunk() -> Callable[..., Any]:
    """`make_chunk(id, ref, *, text=None, title="", regulation=None, kind=None, url=None)`."""
    return _make_chunk


@pytest.fixture
def make_hit() -> Callable[..., Any]:
    """`make_hit(chunk, score=0.5, **rank_kwargs)`."""
    return _make_hit


# --------------------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------------------


class FakeEmbedder:
    """Deterministic embedder with a small dimension. Records every call."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.queries: list[str] = []
        self.document_batches: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for i, ch in enumerate(text):
            vec[i % self.dim] += float(ord(ch) % 7 + 1)
        return vec

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._vector(text)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.document_batches.append(batch)
        return [self._vector(t) for t in batch]


class FakeStore:
    """In-memory stand-in for PgStore.

    `vector` / `keyword` are lists of (Chunk, score) returned by the searches. Calls are
    recorded as tuples: ("vector", embedding, k, regulation) / ("keyword", query, k, regulation).
    """

    def __init__(self, vector=(), keyword=(), *, respect_k: bool = True) -> None:
        self.vector_results = list(vector)
        self.keyword_results = list(keyword)
        self.respect_k = respect_k
        self.calls: list[tuple] = []
        self.upserts: list[tuple[list, list]] = []
        self.reset_calls = 0
        self.init_calls = 0
        self.closed = False

    def vector_search(self, embedding, k, regulation=None):
        self.calls.append(("vector", list(embedding), k, regulation))
        results = self.vector_results[:k] if self.respect_k else self.vector_results
        return list(results)

    def keyword_search(self, query, k, regulation=None):
        self.calls.append(("keyword", query, k, regulation))
        results = self.keyword_results[:k] if self.respect_k else self.keyword_results
        return list(results)

    def init_schema(self) -> None:
        self.init_calls += 1

    def reset(self) -> None:
        self.reset_calls += 1
        self.upserts.clear()

    def upsert(self, chunks, embeddings) -> int:
        chunks = list(chunks)
        embeddings = [list(e) for e in embeddings]
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings differ in length")
        self.upserts.append((chunks, embeddings))
        return len(chunks)

    @property
    def stored(self) -> dict:
        out = {}
        for chunks, _ in self.upserts:
            for c in chunks:
                out[c.id] = c
        return out

    def count(self, regulation=None) -> int:
        return sum(
            1 for c in self.stored.values() if regulation is None or c.regulation == regulation
        )

    def close(self) -> None:
        self.closed = True


class FakeReranker:
    """Scores texts from a dict (text -> score); unknown texts get `default`."""

    def __init__(self, scores: dict[str, float] | None = None, default: float = 0.0) -> None:
        self.scores = dict(scores or {})
        self.default = default
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query, texts):
        texts = list(texts)
        self.calls.append((query, texts))
        return [float(self.scores.get(t, self.default)) for t in texts]


class FakeLLM:
    """LLM fake. `handler(system, user, schema)` returns a data dict or an exception to raise."""

    def __init__(
        self,
        data: dict | None = None,
        *,
        handler: Callable[[str, str, dict], Any] | None = None,
        error: BaseException | None = None,
        model: str = "fake-model-1",
        name: str = "fake",
        input_tokens: int | None = 10,
        output_tokens: int | None = 5,
    ) -> None:
        self.data = data
        self.handler = handler
        self.error = error
        self.model = model
        self.name = name
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.calls: list[SimpleNamespace] = []

    def generate_json(self, system, user, schema):
        from compliance_qa.llm import LLMResult

        self.calls.append(SimpleNamespace(system=system, user=user, schema=schema))
        if self.handler is not None:
            out = self.handler(system, user, schema)
        elif self.error is not None:
            out = self.error
        else:
            out = self.data
        if isinstance(out, BaseException):
            raise out
        return LLMResult(
            data=out,
            model=self.model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )


class FakeRetriever:
    """Retriever fake. `handler(query, k, regulation, mode)` returns hits; else fixed `hits`."""

    def __init__(self, hits=(), *, handler=None) -> None:
        self.hits = list(hits)
        self.handler = handler
        self.calls: list[SimpleNamespace] = []
        self.last_queries: list[str] = []

    def search(self, query, k=8, regulation=None, mode="hybrid_rerank"):
        self.calls.append(SimpleNamespace(query=query, k=k, regulation=regulation, mode=mode))
        hits = self.handler(query, k, regulation, mode) if self.handler else self.hits
        return list(hits)[:k]


class FakeRewriter:
    """QueryRewriter stand-in: returns fixed rewrites (or raises) and records every call."""

    def __init__(self, queries=(), *, error: BaseException | None = None) -> None:
        self.queries = list(queries)
        self.error = error
        self.calls: list[str] = []

    def rewrite(self, question: str) -> list[str]:
        self.calls.append(question)
        if self.error is not None:
            raise self.error
        return list(self.queries)


class FakeAnthropicClient:
    """Records kwargs of `client.beta.messages.create(**kwargs)`."""

    def __init__(self, response=None, error: BaseException | None = None) -> None:
        self.calls: list[dict] = []
        self.response = response
        self.error = error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def anthropic_response(
    text: str | None = '{"answerable": true, "answer": "ok", "citations": []}',
    *,
    model: str = "claude-opus-5-5-20261101",
    stop_reason: str = "end_turn",
    stop_details=None,
    content: list | None = None,
    input_tokens: int = 1234,
    output_tokens: int = 56,
) -> SimpleNamespace:
    if content is None:
        content = [SimpleNamespace(type="thinking", thinking="let me think", signature="sig")]
        if text is not None:
            content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        id="msg_test",
        type="message",
        role="assistant",
        model=model,
        stop_reason=stop_reason,
        stop_details=stop_details,
        content=content,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


class FakeRunner:
    """Injectable runner for ClaudeCodeLLM: runner(cmd, stdin, timeout_s)."""

    def __init__(
        self,
        stdout: str = "",
        *,
        returncode: int = 0,
        stderr: str = "",
        error: BaseException | None = None,
    ) -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr
        self.error = error
        self.calls: list[SimpleNamespace] = []

    def __call__(self, cmd, stdin, timeout_s):
        self.calls.append(SimpleNamespace(cmd=list(cmd), stdin=stdin, timeout_s=timeout_s))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(
            args=list(cmd), returncode=self.returncode, stdout=self.stdout, stderr=self.stderr
        )


class FakeClock:
    """Replacement for time.perf_counter whose value only moves when advanced."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def fakes() -> SimpleNamespace:
    return SimpleNamespace(
        Embedder=FakeEmbedder,
        Store=FakeStore,
        Reranker=FakeReranker,
        LLM=FakeLLM,
        Retriever=FakeRetriever,
        Rewriter=FakeRewriter,
        AnthropicClient=FakeAnthropicClient,
        anthropic_response=anthropic_response,
        Runner=FakeRunner,
        Clock=FakeClock,
    )


@pytest.fixture
def fake_clock(monkeypatch) -> FakeClock:
    """Patch time.perf_counter (globally and as seen by compliance_qa.answer)."""
    import time

    from compliance_qa import answer

    clock = FakeClock()
    monkeypatch.setattr(time, "perf_counter", clock)
    monkeypatch.setattr(answer, "perf_counter", clock, raising=False)
    return clock


# --------------------------------------------------------------------------------------
# Postgres (integration)
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    psycopg = pytest.importorskip("psycopg")
    try:
        with psycopg.connect(TEST_DATABASE_URL, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # any connection failure means "skip"
        pytest.skip(f"Postgres not reachable at {TEST_DATABASE_URL}: {exc}")
    return TEST_DATABASE_URL


@pytest.fixture(scope="session")
def pg_table_prefix() -> str:
    return f"test_chunks_{secrets.token_hex(4)}"


_table_counter = itertools.count(1)


@pytest.fixture
def pg_table(pg_dsn, pg_table_prefix):
    """A unique table name for one test; dropped afterwards."""
    import psycopg
    from psycopg import sql

    name = f"{pg_table_prefix}_{next(_table_counter)}"
    yield name
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(name)))
