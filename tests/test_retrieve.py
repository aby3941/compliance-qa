"""§7 retrieve.py: rrf_fuse and HybridRetriever with a fake store / embedder / reranker."""

from __future__ import annotations

import pytest

from compliance_qa.models import Hit
from compliance_qa.retrieve import MODES, HybridRetriever, rrf_fuse

# --------------------------------------------------------------------------------------
# rrf_fuse
# --------------------------------------------------------------------------------------


def test_rrf_fuse_empty_input():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_rrf_fuse_exact_scores_and_order():
    out = rrf_fuse([["a", "b", "c"], ["b", "c", "d"]])
    assert [i for i, _ in out] == ["b", "c", "a", "d"]
    expected = {
        "b": 1 / 62 + 1 / 61,
        "c": 1 / 63 + 1 / 62,
        "a": 1 / 61,
        "d": 1 / 63,
    }
    for id_, score in out:
        assert score == pytest.approx(expected[id_], rel=1e-12)


def test_rrf_fuse_custom_k():
    out = rrf_fuse([["x", "y"], ["y"]], k=0)
    assert out == [("y", pytest.approx(1 / 2 + 1 / 1)), ("x", pytest.approx(1.0))]


def test_rrf_fuse_single_list_keeps_order():
    out = rrf_fuse([["q", "p", "r"]], k=10)
    assert [i for i, _ in out] == ["q", "p", "r"]
    assert [s for _, s in out] == pytest.approx([1 / 11, 1 / 12, 1 / 13])


def test_rrf_fuse_ties_are_broken_by_id():
    # "b" and "a" have identical scores; result order is by id, not by first appearance
    out = rrf_fuse([["b", "a"], ["a", "b"]])
    assert [i for i, _ in out] == ["a", "b"]
    assert out[0][1] == pytest.approx(out[1][1])
    out = rrf_fuse([["zz"], ["aa"]])
    assert [i for i, _ in out] == ["aa", "zz"]


# --------------------------------------------------------------------------------------
# HybridRetriever fixtures
# --------------------------------------------------------------------------------------

QUERY = "Can a customer make us delete their data?"


@pytest.fixture
def chunks(make_chunk):
    return {
        "A": make_chunk(
            "GDPR:art_17:p1", "GDPR Art. 17(1)", title="Right to erasure", text="erasure"
        ),
        "B": make_chunk("GDPR:art_2:p1", "GDPR Art. 2(1)", title="Material scope", text="scope"),
        "C": make_chunk("GDPR:rct_65", "GDPR Recital 65", text="right to be forgotten"),
        "D": make_chunk("AI_ACT:art_4", "AI Act Art. 4", title="AI literacy", text="literacy"),
        "E": make_chunk("AI_ACT:anx_III:part1", "AI Act Annex III", title="High-risk", text="hr"),
    }


@pytest.fixture
def store(fakes, chunks):
    A, B, C, D, E = (chunks[k] for k in "ABCDE")
    return fakes.Store(
        vector=[(A, 0.91), (B, 0.85), (C, 0.80)],
        keyword=[(C, 7.0), (A, 6.0), (D, 2.0), (E, 1.0)],
    )


def rrf(*ranks: int | None, k: int = 60) -> float:
    return sum(1 / (k + r) for r in ranks if r is not None)


# --------------------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------------------


def test_modes_constant():
    assert MODES == ("vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank")


def test_vector_mode(fakes, store, chunks):
    embedder = fakes.Embedder()
    r = HybridRetriever(store, embedder)
    hits = r.search(QUERY, mode="vector")

    assert embedder.queries == [QUERY]
    assert store.calls == [("vector", embedder._vector(QUERY), 30, None)]
    assert all(isinstance(h, Hit) for h in hits)
    assert hits == [
        Hit(chunk=chunks["A"], score=0.91, vector_rank=1),
        Hit(chunk=chunks["B"], score=0.85, vector_rank=2),
        Hit(chunk=chunks["C"], score=0.80, vector_rank=3),
    ]


def test_keyword_mode(fakes, store, chunks):
    r = HybridRetriever(store, fakes.Embedder())
    hits = r.search(QUERY, mode="keyword", regulation="GDPR")

    assert store.calls == [("keyword", QUERY, 30, "GDPR")]
    assert hits == [
        Hit(chunk=chunks["C"], score=7.0, keyword_rank=1),
        Hit(chunk=chunks["A"], score=6.0, keyword_rank=2),
        Hit(chunk=chunks["D"], score=2.0, keyword_rank=3),
        Hit(chunk=chunks["E"], score=1.0, keyword_rank=4),
    ]


def test_hybrid_mode_fuses_with_rrf(fakes, store, chunks):
    embedder = fakes.Embedder()
    reranker = fakes.Reranker()
    r = HybridRetriever(store, embedder, reranker)
    hits = r.search(QUERY, mode="hybrid", regulation="AI_ACT")

    assert sorted(store.calls, key=lambda c: c[0]) == [
        ("keyword", QUERY, 30, "AI_ACT"),
        ("vector", embedder._vector(QUERY), 30, "AI_ACT"),
    ]
    assert reranker.calls == []  # plain hybrid never reranks
    assert [h.chunk for h in hits] == [chunks[k] for k in "ACBDE"]
    assert hits == [
        Hit(chunk=chunks["A"], score=pytest.approx(rrf(1, 2)), vector_rank=1, keyword_rank=2),
        Hit(chunk=chunks["C"], score=pytest.approx(rrf(3, 1)), vector_rank=3, keyword_rank=1),
        Hit(chunk=chunks["B"], score=pytest.approx(rrf(2)), vector_rank=2, keyword_rank=None),
        Hit(chunk=chunks["D"], score=pytest.approx(rrf(3)), vector_rank=None, keyword_rank=3),
        Hit(chunk=chunks["E"], score=pytest.approx(rrf(4)), vector_rank=None, keyword_rank=4),
    ]
    assert all(h.rerank_score is None for h in hits)


def test_hybrid_uses_configured_rrf_k(fakes, store, chunks):
    r = HybridRetriever(store, fakes.Embedder(), rrf_k=5)
    hits = r.search(QUERY, mode="hybrid")
    assert [h.chunk.id for h in hits] == [chunks[k].id for k in "ACBDE"]
    assert [h.score for h in hits] == pytest.approx(
        [rrf(1, 2, k=5), rrf(3, 1, k=5), rrf(2, k=5), rrf(3, k=5), rrf(4, k=5)]
    )


def test_candidates_limits_store_calls_and_fused_list(fakes, store, chunks):
    store.respect_k = False  # store returns everything; the retriever must cut the fused list
    r = HybridRetriever(store, fakes.Embedder(), candidates=3)
    hits = r.search(QUERY, k=10, mode="hybrid")
    assert {c[2] for c in store.calls} == {3}
    assert [h.chunk.id for h in hits] == [chunks[k].id for k in "ACB"]


def test_hybrid_rerank_resorts_by_reranker_with_stable_ties(fakes, store, chunks):
    A, B, C, D, E = (chunks[k] for k in "ABCDE")
    reranker = fakes.Reranker(
        {
            A.search_text: 0.1,
            C.search_text: 0.9,
            B.search_text: 0.5,
            D.search_text: 0.5,
            E.search_text: -1.0,
        }
    )
    r = HybridRetriever(store, fakes.Embedder(), reranker)
    hits = r.search(QUERY, mode="hybrid_rerank")

    # the reranker sees every candidate's search_text, in hybrid order
    assert reranker.calls == [
        (QUERY, [A.search_text, C.search_text, B.search_text, D.search_text, E.search_text])
    ]
    # B and D tie at 0.5: hybrid order (B before D) is kept, even though "AI_ACT:..." < "GDPR:..."
    assert [h.chunk for h in hits] == [C, B, D, A, E]
    assert [h.score for h in hits] == [0.9, 0.5, 0.5, 0.1, -1.0]
    assert [h.rerank_score for h in hits] == [0.9, 0.5, 0.5, 0.1, -1.0]
    assert [(h.vector_rank, h.keyword_rank) for h in hits] == [
        (3, 1),
        (2, None),
        (None, 3),
        (1, 2),
        (None, 4),
    ]


def test_hybrid_rerank_is_the_default_mode(fakes, store, chunks):
    reranker = fakes.Reranker({chunks["E"].search_text: 5.0})
    r = HybridRetriever(store, fakes.Embedder(), reranker)
    hits = r.search(QUERY)
    assert len(reranker.calls) == 1
    assert hits[0].chunk == chunks["E"]


def test_rerank_happens_before_the_k_cut(fakes, store, chunks):
    reranker = fakes.Reranker({chunks["E"].search_text: 5.0})
    r = HybridRetriever(store, fakes.Embedder(), reranker)
    hits = r.search(QUERY, k=1, mode="hybrid_rerank")
    assert [h.chunk for h in hits] == [chunks["E"]]
    assert hits[0].rerank_score == 5.0


def test_hybrid_rerank_without_reranker_equals_hybrid(fakes, chunks):
    def fresh():
        A, B, C, D, E = (chunks[k] for k in "ABCDE")
        return fakes.Store(
            vector=[(A, 0.91), (B, 0.85), (C, 0.80)],
            keyword=[(C, 7.0), (A, 6.0), (D, 2.0), (E, 1.0)],
        )

    hybrid = HybridRetriever(fresh(), fakes.Embedder()).search(QUERY, mode="hybrid")
    rerank = HybridRetriever(fresh(), fakes.Embedder(), None).search(QUERY, mode="hybrid_rerank")
    assert rerank == hybrid
    assert all(h.rerank_score is None for h in rerank)


@pytest.mark.parametrize(
    "mode", ["vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank"]
)
def test_k_limits_results(fakes, store, mode):
    r = HybridRetriever(store, fakes.Embedder(), fakes.Reranker())
    hits = r.search(QUERY, k=2, mode=mode)
    assert len(hits) == 2


@pytest.mark.parametrize(
    "mode", ["vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank"]
)
def test_regulation_is_passed_to_store(fakes, store, mode):
    r = HybridRetriever(store, fakes.Embedder(), fakes.Reranker())
    r.search(QUERY, regulation="GDPR", mode=mode)
    assert store.calls
    assert all(c[3] == "GDPR" for c in store.calls)
    assert all(c[2] == 30 for c in store.calls)


@pytest.mark.parametrize("mode", ["semantic", "", "HYBRID", "bm25"])
def test_unknown_mode_raises_value_error(fakes, store, mode):
    r = HybridRetriever(store, fakes.Embedder(), fakes.Reranker())
    with pytest.raises(ValueError):
        r.search(QUERY, mode=mode)


@pytest.mark.parametrize(
    "mode", ["vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank"]
)
@pytest.mark.parametrize("query", ["", "   ", "\n\t "])
def test_blank_query_returns_empty_without_store_calls(fakes, store, mode, query):
    embedder = fakes.Embedder()
    reranker = fakes.Reranker()
    r = HybridRetriever(store, embedder, reranker)
    assert r.search(query, mode=mode) == []
    assert store.calls == []
    assert embedder.queries == []
    assert reranker.calls == []


def test_empty_store_results_give_empty_hits(fakes):
    r = HybridRetriever(fakes.Store(), fakes.Embedder(), fakes.Reranker())
    for mode in MODES:
        assert r.search(QUERY, mode=mode) == []
