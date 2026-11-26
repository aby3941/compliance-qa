"""§15.2 retrieve.py multi_query_rerank (+ §15.3 QAService logging of rewrites)."""

from __future__ import annotations

import logging
from collections import Counter

import pytest

from compliance_qa import retrieve
from compliance_qa.answer import QAService
from compliance_qa.llm import LLMError
from compliance_qa.models import Hit
from compliance_qa.retrieve import HybridRetriever

Q = "How do I fix my wrong address?"
R1 = "rectification of inaccurate personal data"
R2 = "right to rectification"


class TaggedEmbedder:
    """Embeds each distinct text to its own vector so the store can tell which query it got."""

    dim = 8

    def __init__(self) -> None:
        self.queries: list[str] = []
        self._by_vector: dict[tuple[float, ...], str] = {}

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        for vec, known in self._by_vector.items():
            if known == text:
                return list(vec)
        vec = (float(len(self._by_vector) + 1),) + (0.0,) * (self.dim - 1)
        self._by_vector[vec] = text
        return list(vec)

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def text_for(self, embedding) -> str:
        return self._by_vector[tuple(float(x) for x in embedding)]


class QueryStore:
    """Store fake whose results depend on the query (vector results via TaggedEmbedder)."""

    def __init__(self, embedder: TaggedEmbedder, vector: dict, keyword: dict) -> None:
        self.embedder = embedder
        self.vector = vector
        self.keyword = keyword
        self.calls: list[tuple[str, str, int, str | None]] = []

    def vector_search(self, embedding, k, regulation=None):
        query = self.embedder.text_for(embedding)
        self.calls.append(("vector", query, k, regulation))
        return list(self.vector.get(query, []))[:k]

    def keyword_search(self, query, k, regulation=None):
        self.calls.append(("keyword", query, k, regulation))
        return list(self.keyword.get(query, []))[:k]


@pytest.fixture
def chunks(make_chunk):
    return {
        "A": make_chunk("GDPR:art_16", "GDPR Art. 16", title="Right to rectification", text="rect"),
        "B": make_chunk("GDPR:art_5:p1", "GDPR Art. 5(1)", title="Principles", text="accurate"),
        "C": make_chunk("GDPR:rct_65", "GDPR Recital 65", text="rectified"),
        "D": make_chunk("GDPR:art_19", "GDPR Art. 19", title="Notification", text="notify"),
        "E": make_chunk("GDPR:art_12:p1", "GDPR Art. 12(1)", title="Transparency", text="concise"),
        "F": make_chunk("GDPR:art_18:p1", "GDPR Art. 18(1)", title="Restriction", text="contested"),
    }


@pytest.fixture
def make_parts(chunks):
    """Fresh (store, embedder) pairs with the same per-query results."""

    def make():
        A, B, C, D, E, F = (chunks[x] for x in "ABCDEF")
        embedder = TaggedEmbedder()
        store = QueryStore(
            embedder,
            vector={Q: [(A, 0.81), (B, 0.77)], R1: [(C, 0.9), (A, 0.7)], R2: [(D, 0.6)]},
            keyword={Q: [(E, 3.0), (B, 2.0)], R1: [(C, 4.0)], R2: [(F, 5.0), (C, 1.0)]},
        )
        return store, embedder

    return make


def rrf(*ranks: int, k: int = 60) -> float:
    return sum(1 / (k + r) for r in ranks)


# Fused order (k=60): C = 1/61+1/61+1/62, A = 1/61+1/62, B = 2/62, then E, F, D tie at 1/61
# and are ordered by id ("GDPR:art_12:p1" < "GDPR:art_18:p1" < "GDPR:art_19").
FUSED = ["C", "A", "B", "E", "F", "D"]


@pytest.fixture
def rrf_spy(monkeypatch):
    calls: list[tuple[list[list[str]], int]] = []
    original = retrieve.rrf_fuse

    def spy(rankings, k=60):
        rankings = [list(r) for r in rankings]
        calls.append((rankings, k))
        return original(rankings, k)

    monkeypatch.setattr(retrieve, "rrf_fuse", spy)
    return calls


# --------------------------------------------------------------------------------------
# multi_query_rerank
# --------------------------------------------------------------------------------------


def test_multi_query_rerank_is_a_mode():
    assert "multi_query_rerank" in retrieve.MODES


def test_multi_query_calls_rewriter_once_and_searches_every_query(fakes, make_parts):
    store, embedder = make_parts()
    rewriter = fakes.Rewriter([R1, R2])
    r = HybridRetriever(store, embedder, fakes.Reranker(), rewriter=rewriter)
    r.search(Q, mode="multi_query_rerank", regulation="GDPR")

    assert rewriter.calls == [Q]
    assert Counter(embedder.queries) == Counter({Q: 1, R1: 1, R2: 1})
    assert Counter((kind, query) for kind, query, _, _ in store.calls) == Counter(
        {(kind, query): 1 for kind in ("vector", "keyword") for query in (Q, R1, R2)}
    )
    assert {(k, regulation) for _, _, k, regulation in store.calls} == {(30, "GDPR")}


def test_multi_query_fuses_all_lists_in_one_call_in_spec_order(fakes, make_parts, chunks, rrf_spy):
    store, embedder = make_parts()
    r = HybridRetriever(
        store, embedder, fakes.Reranker(), rrf_k=7, rewriter=fakes.Rewriter([R1, R2])
    )
    r.search(Q, mode="multi_query_rerank")

    ids = {name: c.id for name, c in chunks.items()}
    assert rrf_spy == [
        (
            [
                [ids["A"], ids["B"]],  # original, vector
                [ids["E"], ids["B"]],  # original, keyword
                [ids["C"], ids["A"]],  # rewrite 1, vector
                [ids["C"]],  # rewrite 1, keyword
                [ids["D"]],  # rewrite 2, vector
                [ids["F"], ids["C"]],  # rewrite 2, keyword
            ],
            7,
        )
    ]


def test_multi_query_without_reranker_scores_are_rrf_and_ranks_come_from_original_lists(
    fakes, make_parts, chunks
):
    store, embedder = make_parts()
    r = HybridRetriever(store, embedder, None, rewriter=fakes.Rewriter([R1, R2]))
    hits = r.search(Q, mode="multi_query_rerank")
    c = chunks
    assert hits == [
        Hit(chunk=c["C"], score=pytest.approx(rrf(1, 1, 2)), vector_rank=None, keyword_rank=None),
        Hit(chunk=c["A"], score=pytest.approx(rrf(1, 2)), vector_rank=1, keyword_rank=None),
        Hit(chunk=c["B"], score=pytest.approx(rrf(2, 2)), vector_rank=2, keyword_rank=2),
        Hit(chunk=c["E"], score=pytest.approx(rrf(1)), vector_rank=None, keyword_rank=1),
        Hit(chunk=c["F"], score=pytest.approx(rrf(1)), vector_rank=None, keyword_rank=None),
        Hit(chunk=c["D"], score=pytest.approx(rrf(1)), vector_rank=None, keyword_rank=None),
    ]


def test_multi_query_reranks_against_the_original_question(fakes, make_parts, chunks):
    c = chunks
    reranker = fakes.Reranker(
        {
            c["A"].search_text: 0.9,
            c["B"].search_text: 0.5,
            c["E"].search_text: 0.5,
            c["C"].search_text: 0.2,
            c["F"].search_text: 0.1,
            c["D"].search_text: -1.0,
        }
    )
    store, embedder = make_parts()
    r = HybridRetriever(store, embedder, reranker, rewriter=fakes.Rewriter([R1, R2]))
    hits = r.search(Q, mode="multi_query_rerank")

    assert reranker.calls == [(Q, [c[x].search_text for x in FUSED])]
    # B and E tie at 0.5: fused order (B before E) is kept, although E's id sorts first
    assert [h.chunk for h in hits] == [c[x] for x in "ABECFD"]
    assert [h.score for h in hits] == [0.9, 0.5, 0.5, 0.2, 0.1, -1.0]
    assert [h.rerank_score for h in hits] == [0.9, 0.5, 0.5, 0.2, 0.1, -1.0]
    assert [(h.vector_rank, h.keyword_rank) for h in hits] == [
        (1, None),
        (2, 2),
        (None, 1),
        (None, None),
        (None, None),
        (None, None),
    ]


def test_multi_query_candidates_and_k(fakes, make_parts, chunks):
    reranker = fakes.Reranker()
    store, embedder = make_parts()
    r = HybridRetriever(store, embedder, reranker, candidates=4, rewriter=fakes.Rewriter([R1, R2]))
    hits = r.search(Q, k=2, mode="multi_query_rerank")
    assert {k for _, _, k, _ in store.calls} == {4}
    assert reranker.calls[0][1] == [chunks[x].search_text for x in FUSED[:4]]
    assert len(hits) == 2


def test_positional_arguments_are_unchanged(fakes, make_parts, rrf_spy):
    store, embedder = make_parts()
    r = HybridRetriever(store, embedder, None, 5, 11, rewriter=fakes.Rewriter([R1]))
    r.search(Q, mode="multi_query_rerank")
    assert {k for _, _, k, _ in store.calls} == {5}
    assert [k for _, k in rrf_spy] == [11]


@pytest.mark.parametrize("with_reranker", [True, False])
@pytest.mark.parametrize("rewrites", [None, []], ids=["no-rewriter", "empty-rewrites"])
def test_multi_query_without_rewrites_equals_hybrid_rerank(
    fakes, make_parts, chunks, with_reranker, rewrites
):
    scores = {c.search_text: float(i) for i, c in enumerate(chunks.values())}

    def reranker():
        return fakes.Reranker(scores) if with_reranker else None

    store, embedder = make_parts()
    expected = HybridRetriever(store, embedder, reranker()).search(Q, mode="hybrid_rerank")

    store, embedder = make_parts()
    rewriter = None if rewrites is None else fakes.Rewriter(rewrites)
    r = HybridRetriever(store, embedder, reranker(), rewriter=rewriter)
    assert r.search(Q, mode="multi_query_rerank") == expected
    assert r.last_queries == [Q]
    if rewriter is not None:
        assert rewriter.calls == [Q]


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid", "hybrid_rerank"])
def test_other_modes_never_call_the_rewriter(fakes, make_parts, mode):
    store, embedder = make_parts()
    rewriter = fakes.Rewriter([R1, R2])
    r = HybridRetriever(store, embedder, fakes.Reranker(), rewriter=rewriter)
    r.search(Q, mode=mode)
    assert rewriter.calls == []
    assert R1 not in embedder.queries and all(q != R1 for _, q, _, _ in store.calls)
    assert r.last_queries == []


def test_last_queries(fakes, make_parts):
    store, embedder = make_parts()
    r = HybridRetriever(store, embedder, fakes.Reranker(), rewriter=fakes.Rewriter([R1, R2]))
    assert r.last_queries == []
    r.search(Q, mode="multi_query_rerank")
    assert r.last_queries == [Q, R1, R2]
    r.search(Q, mode="hybrid_rerank")  # other modes leave it alone
    assert r.last_queries == [Q, R1, R2]


@pytest.mark.parametrize("query", ["", "   "])
def test_multi_query_blank_query_makes_no_calls(fakes, make_parts, query):
    store, embedder = make_parts()
    rewriter = fakes.Rewriter([R1, R2])
    reranker = fakes.Reranker()
    r = HybridRetriever(store, embedder, reranker, rewriter=rewriter)
    assert r.search(query, mode="multi_query_rerank") == []
    assert rewriter.calls == [] and store.calls == [] and embedder.queries == []
    assert reranker.calls == []


def test_multi_query_with_the_real_query_rewriter(fakes, make_parts):
    from compliance_qa.rewrite import REWRITE_SYSTEM_PROMPT, QueryRewriter

    llm = fakes.LLM({"queries": [R1, f"  {Q.upper()}  ", R2]})
    store, embedder = make_parts()
    r = HybridRetriever(store, embedder, fakes.Reranker(), rewriter=QueryRewriter(llm))
    r.search(Q, mode="multi_query_rerank")
    assert len(llm.calls) == 1
    assert llm.calls[0].system == REWRITE_SYSTEM_PROMPT
    assert llm.calls[0].user == Q
    assert r.last_queries == [Q, R1, R2]


def test_rewriter_llm_error_falls_back_to_hybrid_rerank(fakes, make_parts, chunks):
    from compliance_qa.rewrite import QueryRewriter

    scores = {c.search_text: float(i) for i, c in enumerate(chunks.values())}
    store, embedder = make_parts()
    expected = HybridRetriever(store, embedder, fakes.Reranker(scores)).search(
        Q, mode="hybrid_rerank"
    )

    store, embedder = make_parts()
    rewriter = QueryRewriter(fakes.LLM(error=LLMError("overloaded")))
    r = HybridRetriever(store, embedder, fakes.Reranker(scores), rewriter=rewriter)
    assert r.search(Q, mode="multi_query_rerank") == expected


# --------------------------------------------------------------------------------------
# QAService logs the rewrites in multi_query_rerank mode (§15.3)
# --------------------------------------------------------------------------------------


def test_service_logs_rewritten_queries_at_info_in_multi_query_mode(
    fakes, make_hit, chunks, caplog
):
    hits = [make_hit(chunks["A"], score=0.9)]

    def handler(query, k, regulation, mode):
        retriever.last_queries = [query, R1, R2]
        return hits

    retriever = fakes.Retriever(handler=handler)
    llm = fakes.LLM(
        {
            "answerable": True,
            "answer": "Ask for rectification [1].",
            "citations": [{"source": 1, "quote": "rect"}],
        }
    )
    with caplog.at_level(logging.INFO):
        QAService(retriever, llm, mode="multi_query_rerank").ask(f"  {Q}  ")
    assert retriever.calls[0].mode == "multi_query_rerank"
    info = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.INFO)
    assert R1 in info and R2 in info
    # §17: only the rewrites (last_queries[1:]) are logged, never the user's question
    for record in caplog.records:
        assert Q not in record.getMessage(), record.getMessage()
        assert Q not in str(record.args), record.args


def _answering_llm(fakes):
    return fakes.LLM(
        {
            "answerable": True,
            "answer": "Ask for rectification [1].",
            "citations": [{"source": 1, "quote": "rect"}],
        }
    )


@pytest.mark.parametrize("mode", ["vector", "keyword", "hybrid", "hybrid_rerank"])
def test_service_does_not_log_rewrites_in_other_modes(fakes, make_hit, chunks, caplog, mode):
    retriever = fakes.Retriever(hits=[make_hit(chunks["A"], score=0.9)])
    retriever.last_queries = [Q, R1, R2]  # stale value from an earlier multi-query search
    with caplog.at_level(logging.DEBUG):
        QAService(retriever, _answering_llm(fakes), mode=mode).ask(Q)
    assert retriever.calls[0].mode == mode
    text = " ".join(r.getMessage() for r in caplog.records)
    assert R1 not in text and R2 not in text


# --------------------------------------------------------------------------------------
# round-2 review: stripped question, per-thread last_queries
# --------------------------------------------------------------------------------------


def test_multi_query_rewrites_the_stripped_question(fakes, make_parts):
    store, embedder = make_parts()
    rewriter = fakes.Rewriter([R1])
    r = HybridRetriever(store, embedder, fakes.Reranker(), rewriter=rewriter)
    r.search(f"  {Q}\n ", mode="multi_query_rerank")
    assert rewriter.calls == [Q]
    assert r.last_queries == [Q, R1]
    assert ("keyword", Q, 30, None) in store.calls


def test_last_queries_is_per_thread(fakes, make_parts):
    import threading

    Q2 = "Is CV screening high-risk?"
    rewrites = {Q: [R1, R2], Q2: ["recruitment or selection of natural persons"]}
    inside_rewrite = threading.Barrier(2, timeout=10)
    after_search = threading.Barrier(2, timeout=10)

    class BarrierRewriter:
        def rewrite(self, question):
            inside_rewrite.wait()  # both searches are in flight at the same time
            return list(rewrites[question])

    store, embedder = make_parts()
    r = HybridRetriever(store, embedder, fakes.Reranker(), rewriter=BarrierRewriter())
    seen: dict[str, list[str]] = {}
    errors: list[BaseException] = []

    def worker(question):
        try:
            r.search(question, mode="multi_query_rerank")
            after_search.wait()  # both threads have finished their search before reading
            seen[question] = list(r.last_queries)
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(q,)) for q in (Q, Q2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert not errors, errors
    assert seen == {Q: [Q, *rewrites[Q]], Q2: [Q2, *rewrites[Q2]]}

    other: list[list[str]] = []
    t = threading.Thread(target=lambda: other.append(list(r.last_queries)))
    t.start()
    t.join(timeout=10)
    assert other == [[]]
    assert r.last_queries == []  # the main thread never searched
