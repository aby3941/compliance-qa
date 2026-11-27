"""§1 models.py: Chunk, Hit, ref_base."""

from __future__ import annotations

import dataclasses

import pytest

from compliance_qa.models import Chunk, Hit, ref_base

URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679#art_17"


def _article() -> Chunk:
    return Chunk(
        id="GDPR:art_17:p1",
        regulation="GDPR",
        kind="article",
        ref="GDPR Art. 17(1)",
        title="Right to erasure (‘right to be forgotten’)",
        text=(
            "1. The data subject shall have the right to obtain erasure.\n(a) no longer necessary;"
        ),
        url=URL,
    )


def _recital() -> Chunk:
    return Chunk(
        id="GDPR:rct_65",
        regulation="GDPR",
        kind="recital",
        ref="GDPR Recital 65",
        title="",
        text="A data subject should have the right to have personal data rectified.",
        url=URL.replace("art_17", "rct_65"),
    )


def test_search_text_with_title_puts_ref_and_title_on_first_line():
    chunk = _article()
    assert chunk.search_text == (
        "GDPR Art. 17(1) Right to erasure (‘right to be forgotten’)\n"
        "1. The data subject shall have the right to obtain erasure.\n(a) no longer necessary;"
    )


def test_search_text_without_title_is_ref_then_text():
    chunk = _recital()
    assert chunk.search_text == (
        "GDPR Recital 65\nA data subject should have the right to have personal data rectified."
    )


def test_chunk_fields_and_value_equality():
    a, b = _article(), _article()
    assert a == b
    assert a.id == "GDPR:art_17:p1"
    assert a.regulation == "GDPR"
    assert a.kind == "article"
    assert a.url == URL


def test_chunk_is_frozen():
    chunk = _article()
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "changed"  # type: ignore[misc]


def test_hit_defaults_are_none():
    hit = Hit(chunk=_article(), score=0.25)
    assert hit.chunk == _article()
    assert hit.score == 0.25
    assert hit.vector_rank is None
    assert hit.keyword_rank is None
    assert hit.rerank_score is None


def test_hit_holds_ranks_and_is_frozen():
    hit = Hit(chunk=_recital(), score=0.1, vector_rank=2, keyword_rank=1, rerank_score=3.5)
    assert (hit.vector_rank, hit.keyword_rank, hit.rerank_score) == (2, 1, 3.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        hit.score = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ("GDPR Art. 17(1)", "GDPR Art. 17"),
        ("GDPR Art. 17(3)", "GDPR Art. 17"),
        ("AI Act Art. 5(1)", "AI Act Art. 5"),
        ("GDPR Art. 83(10)", "GDPR Art. 83"),
        ("AI Act Art. 113(3)", "AI Act Art. 113"),
        ("GDPR Art. 4", "GDPR Art. 4"),
        ("GDPR Art. 17", "GDPR Art. 17"),
        ("GDPR Recital 65", "GDPR Recital 65"),
        ("AI Act Recital 1", "AI Act Recital 1"),
        ("AI Act Annex III", "AI Act Annex III"),
    ],
)
def test_ref_base(ref, expected):
    assert ref_base(ref) == expected


def test_ref_base_is_idempotent():
    assert ref_base(ref_base("AI Act Art. 50(4)")) == "AI Act Art. 50"


def test_ref_base_identity_is_equality_not_prefix():
    assert ref_base("GDPR Art. 1") != ref_base("GDPR Art. 17(1)")
    assert ref_base("AI Act Art. 5(1)") != ref_base("AI Act Art. 50(1)")
    assert ref_base("GDPR Art. 17(1)") == ref_base("GDPR Art. 17(3)")
