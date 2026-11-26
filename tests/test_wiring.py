"""§15.3 wiring: retrieval_mode in build_service, QueryRewriter attached by build_retriever."""

from __future__ import annotations

import subprocess

import pytest

from compliance_qa import llm as llm_mod
from compliance_qa import wiring
from compliance_qa.config import Settings
from compliance_qa.retrieve import HybridRetriever

QUESTION = "Can a customer make us delete their data?"
GOOD_RAW = {
    "answerable": True,
    "answer": "Yes, they can ask for erasure [1].",
    "citations": [{"source": 1, "quote": "erasure"}],
}


def _patch_make_llm(monkeypatch, factory) -> None:
    monkeypatch.setattr(llm_mod, "make_llm", factory)
    monkeypatch.setattr(wiring, "make_llm", factory, raising=False)


@pytest.fixture
def parts(monkeypatch, fakes, make_chunk):
    """Replace the model/DB builders; return the fakes build_retriever will receive."""
    chunk = make_chunk(
        "GDPR:art_17:p1", "GDPR Art. 17(1)", title="Right to erasure", text="erasure"
    )
    embedder = fakes.Embedder()
    store = fakes.Store(vector=[(chunk, 0.9)], keyword=[(chunk, 1.0)])
    monkeypatch.setattr(wiring, "build_embedder", lambda s: embedder)
    monkeypatch.setattr(wiring, "build_store", lambda s, dim: store)
    monkeypatch.setattr(wiring, "build_reranker", lambda s: None)
    return store, embedder


# --------------------------------------------------------------------------------------
# build_retriever
# --------------------------------------------------------------------------------------


def test_build_retriever_attaches_a_query_rewriter_without_calling_it(monkeypatch, fakes, parts):
    from compliance_qa.rewrite import REWRITE_SYSTEM_PROMPT

    store, _ = parts
    llm = fakes.LLM({"queries": ["right to erasure of personal data"]})
    built: list[Settings] = []

    def make_llm(settings, timeout_s=None):
        built.append(settings)
        return llm

    _patch_make_llm(monkeypatch, make_llm)
    settings = Settings()
    retriever = wiring.build_retriever(settings)

    assert isinstance(retriever, HybridRetriever)
    assert built == [settings]
    assert llm.calls == []  # constructing makes no call

    retriever.search(QUESTION, mode="hybrid_rerank")
    assert llm.calls == []  # only multi_query_rerank uses the rewriter

    retriever.search(QUESTION, mode="multi_query_rerank")
    assert len(llm.calls) == 1
    assert llm.calls[0].system == REWRITE_SYSTEM_PROMPT
    assert llm.calls[0].user == QUESTION
    assert retriever.last_queries == [QUESTION, "right to erasure of personal data"]
    assert ("keyword", "right to erasure of personal data", 30, None) in store.calls


@pytest.mark.parametrize(
    "settings",
    [Settings(llm_backend="auto"), Settings(llm_backend="anthropic", anthropic_api_key="sk-test")],
    ids=["claude-code", "anthropic"],
)
def test_build_retriever_with_real_llm_factory_makes_no_call(monkeypatch, parts, settings):
    def no_process(*args, **kwargs):
        raise AssertionError("building the retriever must not run any process")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    retriever = wiring.build_retriever(settings)
    assert isinstance(retriever, HybridRetriever)
    assert retriever.last_queries == []


# --------------------------------------------------------------------------------------
# build_service
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["bogus", "HYBRID_RERANK", "multi_query"])
def test_build_service_unknown_mode_raises_before_building_anything(monkeypatch, mode):
    def must_not_build(*args, **kwargs):
        raise AssertionError("nothing may be built for an unknown retrieval mode")

    for name in ("build_retriever", "build_embedder", "build_store", "build_reranker"):
        monkeypatch.setattr(wiring, name, must_not_build)
    _patch_make_llm(monkeypatch, must_not_build)

    with pytest.raises(ValueError):
        wiring.build_service(Settings(retrieval_mode=mode))


@pytest.mark.parametrize(
    ("settings_kwargs", "expected_mode"),
    [
        ({}, "hybrid_rerank"),
        ({"retrieval_mode": "multi_query_rerank", "top_k": 5}, "multi_query_rerank"),
        ({"retrieval_mode": "hybrid"}, "hybrid"),
    ],
)
def test_build_service_uses_settings_retrieval_mode(
    monkeypatch, fakes, make_chunk, make_hit, settings_kwargs, expected_mode
):
    settings = Settings(**settings_kwargs)
    hit = make_hit(make_chunk("GDPR:art_17:p1", "GDPR Art. 17(1)", text="erasure"), score=0.9)
    retriever = fakes.Retriever(hits=[hit])
    monkeypatch.setattr(wiring, "build_retriever", lambda s: retriever)
    _patch_make_llm(monkeypatch, lambda s, timeout_s=None: fakes.LLM(GOOD_RAW))

    service = wiring.build_service(settings)
    answer = service.ask(QUESTION)

    assert answer.answerable is True
    assert [(c.mode, c.k) for c in retriever.calls] == [(expected_mode, settings.top_k)]


# --------------------------------------------------------------------------------------
# §17: the rewriter gets its own timeout
# --------------------------------------------------------------------------------------


def test_build_retriever_builds_the_rewriter_llm_with_the_rewrite_timeout(
    monkeypatch, fakes, parts
):
    calls: list[tuple[Settings, float | None]] = []

    def make_llm(settings, timeout_s=None):
        calls.append((settings, timeout_s))
        return fakes.LLM({"queries": []})

    _patch_make_llm(monkeypatch, make_llm)
    settings = Settings(rewrite_timeout_s=4.0)
    wiring.build_retriever(settings)
    assert calls == [(settings, 4.0)]


def test_rewrite_timeout_reaches_the_claude_code_process(monkeypatch, parts):
    import json

    seen: list[dict] = []

    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        payload = {"is_error": False, "structured_output": {"queries": ["right to erasure"]}}
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(payload), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    settings = Settings(llm_backend="claude-code", rewrite_timeout_s=3.0)
    retriever = wiring.build_retriever(settings)
    retriever.search(QUESTION, mode="multi_query_rerank")
    assert [kwargs["timeout"] for kwargs in seen] == [3.0]
    assert retriever.last_queries == [QUESTION, "right to erasure"]


def test_rewrite_timeout_falls_back_to_the_original_question(monkeypatch, parts):
    def timing_out(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(subprocess, "run", timing_out)
    retriever = wiring.build_retriever(Settings(llm_backend="claude-code", rewrite_timeout_s=0.5))
    hits = retriever.search(QUESTION, mode="multi_query_rerank")
    assert [h.chunk.id for h in hits] == ["GDPR:art_17:p1"]
    assert retriever.last_queries == [QUESTION]
