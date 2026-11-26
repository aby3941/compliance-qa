"""§12.1 api.py via FastAPI's TestClient with an injected service (fake retriever + fake LLM)."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from compliance_qa.answer import QAService
from compliance_qa.api import create_app
from compliance_qa.llm import LLMError

QUESTION = "Can a customer make us delete their data?"
ERASURE_TEXT = (
    "1. The data subject shall have the right to obtain from the controller the erasure of "
    "personal data."
)
GOOD_RAW = {
    "answerable": True,
    "answer": "Yes, they can ask for erasure [1].",
    "citations": [{"source": 1, "quote": "the erasure of personal data"}],
}


@pytest.fixture
def hits(make_chunk, make_hit):
    erasure = make_chunk(
        "GDPR:art_17:p1", "GDPR Art. 17(1)", title="Right to erasure", text=ERASURE_TEXT
    )
    recital = make_chunk(
        "GDPR:rct_65", "GDPR Recital 65", text="A data subject should have the right."
    )
    return [
        make_hit(erasure, score=0.93, vector_rank=1, keyword_rank=2, rerank_score=0.93),
        make_hit(recital, score=0.21, vector_rank=None, keyword_rank=1, rerank_score=0.21),
    ]


@pytest.fixture
def parts(fakes, hits):
    retriever = fakes.Retriever(hits=hits)
    llm = fakes.LLM(GOOD_RAW, name="anthropic", model="claude-opus-5-5-20261101")
    service = QAService(retriever, llm)
    calls = {"factory": 0}

    def factory():
        calls["factory"] += 1
        return service

    return SimpleNamespace(
        retriever=retriever, llm=llm, service=service, factory=factory, calls=calls
    )


@pytest.fixture
def client(parts):
    with TestClient(create_app(parts.factory)) as c:
        yield c


# --------------------------------------------------------------------------------------
# /health and /
# --------------------------------------------------------------------------------------


def test_health_does_not_create_the_service(client, parts):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}
    assert parts.calls["factory"] == 0


def test_root_serves_the_ui(client, parts):
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    html = res.text
    assert "Compliance Q&amp;A" in html or "Compliance Q&A" in html
    assert "GDPR and EU AI Act, answered with citations" in html
    assert "Not legal advice." in html
    # self-contained: no external scripts / stylesheets
    assert not re.search(r"<script[^>]+src=[\"']https?://", html, re.I)
    assert not re.search(r"<link[^>]+href=[\"']https?://", html, re.I)
    assert parts.calls["factory"] == 0


def test_default_factory_is_lazy_and_uses_wiring(monkeypatch, parts):
    from compliance_qa import api, config, wiring

    built: list[object] = []

    def fake_build_service(settings):
        built.append(settings)
        return parts.service

    monkeypatch.setattr(config.Settings, "from_env", classmethod(lambda cls, env=None: cls()))
    monkeypatch.setattr(wiring, "build_service", fake_build_service)
    monkeypatch.setattr(api, "build_service", fake_build_service, raising=False)

    with TestClient(create_app()) as c:
        assert c.get("/health").status_code == 200
        assert built == []
        res = c.post("/ask", json={"question": QUESTION})
        assert res.status_code == 200
        c.post("/ask", json={"question": QUESTION})
    assert len(built) == 1


# --------------------------------------------------------------------------------------
# /ask
# --------------------------------------------------------------------------------------


def test_ask_happy_path(client, parts, hits):
    res = client.post("/ask", json={"question": QUESTION, "regulation": "GDPR"})
    assert res.status_code == 200
    body = res.json()
    assert set(body) == {
        "question",
        "answerable",
        "answer",
        "citations",
        "sources",
        "guardrail",
        "backend",
        "model",
        "retrieval_ms",
        "generation_ms",
    }
    assert body["question"] == QUESTION
    assert body["answerable"] is True
    assert body["answer"] == "Yes, they can ask for erasure [1]."
    assert body["guardrail"] is None
    assert body["backend"] == "anthropic"
    assert body["model"] == "claude-opus-5-5-20261101"
    assert body["citations"] == [
        {
            "n": 1,
            "ref": "GDPR Art. 17(1)",
            "url": hits[0].chunk.url,
            "quote": "the erasure of personal data",
            "quote_verified": True,
        }
    ]
    assert body["sources"] == [
        {
            "n": 1,
            "id": "GDPR:art_17:p1",
            "ref": "GDPR Art. 17(1)",
            "title": "Right to erasure",
            "url": hits[0].chunk.url,
            "score": 0.93,
        },
        {
            "n": 2,
            "id": "GDPR:rct_65",
            "ref": "GDPR Recital 65",
            "title": "",
            "url": hits[1].chunk.url,
            "score": 0.21,
        },
    ]
    assert isinstance(body["retrieval_ms"], int)
    assert isinstance(body["generation_ms"], int)
    assert [(c.query, c.regulation) for c in parts.retriever.calls] == [(QUESTION, "GDPR")]
    assert parts.calls["factory"] == 1


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"question": QUESTION}, None),
        ({"question": QUESTION, "regulation": None}, None),
        ({"question": QUESTION, "regulation": "AI_ACT"}, "AI_ACT"),
    ],
)
def test_ask_regulation_is_optional(client, parts, payload, expected):
    res = client.post("/ask", json=payload)
    assert res.status_code == 200
    assert parts.retriever.calls[-1].regulation == expected


def test_service_is_created_once_and_cached(client, parts):
    for _ in range(3):
        assert client.post("/ask", json={"question": QUESTION}).status_code == 200
    assert parts.calls["factory"] == 1


@pytest.mark.parametrize("question", ["abc", "a" * 500, "  " + "a" * 500 + "  ", "  abc  "])
def test_ask_accepts_question_length_bounds_after_strip(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 200


@pytest.mark.parametrize("question", ["", "  ", "ab", "  ab  ", "a" * 501, "\n\tab\n"])
def test_ask_rejects_short_or_long_question(client, parts, question):
    res = client.post("/ask", json={"question": question})
    assert res.status_code == 422
    assert parts.llm.calls == []


@pytest.mark.parametrize("regulation", ["CCPA", "gdpr", "", "AI Act"])
def test_ask_rejects_unknown_regulation(client, parts, regulation):
    res = client.post("/ask", json={"question": QUESTION, "regulation": regulation})
    assert res.status_code == 422
    assert parts.llm.calls == []


def test_ask_requires_question(client):
    assert client.post("/ask", json={"regulation": "GDPR"}).status_code == 422


def test_ask_llm_error_is_502_with_detail(fakes, hits):
    service = QAService(
        fakes.Retriever(hits=hits), fakes.LLM(error=LLMError("rate limited by upstream"))
    )
    with TestClient(create_app(lambda: service)) as c:
        res = c.post("/ask", json={"question": QUESTION})
    assert res.status_code == 502
    assert res.json() == {"detail": "The language model failed: rate limited by upstream"}


# --------------------------------------------------------------------------------------
# /search
# --------------------------------------------------------------------------------------


def test_search_shape_and_defaults(client, parts, hits):
    res = client.get("/search", params={"q": "erasure"})
    assert res.status_code == 200
    body = res.json()
    assert set(body) == {"hits"}
    assert body["hits"] == [
        {
            "id": "GDPR:art_17:p1",
            "ref": "GDPR Art. 17(1)",
            "title": "Right to erasure",
            "url": hits[0].chunk.url,
            "text": ERASURE_TEXT,
            "score": 0.93,
            "vector_rank": 1,
            "keyword_rank": 2,
            "rerank_score": 0.93,
        },
        {
            "id": "GDPR:rct_65",
            "ref": "GDPR Recital 65",
            "title": "",
            "url": hits[1].chunk.url,
            "text": "A data subject should have the right.",
            "score": 0.21,
            "vector_rank": None,
            "keyword_rank": 1,
            "rerank_score": 0.21,
        },
    ]
    assert [(c.query, c.k, c.regulation, c.mode) for c in parts.retriever.calls] == [
        ("erasure", 8, None, "hybrid_rerank")
    ]
    assert parts.llm.calls == []


def test_search_passes_parameters(client, parts):
    res = client.get(
        "/search", params={"q": "high-risk", "k": 1, "regulation": "AI_ACT", "mode": "vector"}
    )
    assert res.status_code == 200
    assert len(res.json()["hits"]) == 1
    call = parts.retriever.calls[-1]
    assert (call.query, call.k, call.regulation, call.mode) == ("high-risk", 1, "AI_ACT", "vector")


@pytest.mark.parametrize("k", [1, 20])
def test_search_k_bounds_accepted(client, k):
    assert client.get("/search", params={"q": "erasure", "k": k}).status_code == 200


@pytest.mark.parametrize("k", [0, 21, -1, 1000])
def test_search_k_out_of_bounds_is_422(client, parts, k):
    assert client.get("/search", params={"q": "erasure", "k": k}).status_code == 422
    assert parts.retriever.calls == []


@pytest.mark.parametrize(
    "mode", ["vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank"]
)
def test_search_accepts_every_mode(client, parts, mode):
    assert client.get("/search", params={"q": "erasure", "mode": mode}).status_code == 200
    assert parts.retriever.calls[-1].mode == mode


@pytest.mark.parametrize("mode", ["semantic", "HYBRID", ""])
def test_search_unknown_mode_is_422(client, parts, mode):
    assert client.get("/search", params={"q": "erasure", "mode": mode}).status_code == 422
    assert parts.retriever.calls == []
