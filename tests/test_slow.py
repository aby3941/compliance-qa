"""Slow tests: the full official documents in data/raw and the real fastembed models."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"]
PART_SUFFIX = re.compile(r":part\d+$")


def _parse(key: str):
    from compliance_qa.parse import parse_regulation
    from compliance_qa.sources import get_source, raw_path

    src = get_source(key)
    path = raw_path(RAW.parent, src)
    if not path.exists():
        pytest.skip(f"{path} is missing (run `cqa download`)")
    return parse_regulation(path.read_bytes(), src)


@pytest.fixture(scope="module")
def gdpr_full():
    return _parse("GDPR")


@pytest.fixture(scope="module")
def ai_act_full():
    return _parse("AI_ACT")


def _numbers(chunks, pattern: str) -> set:
    out = set()
    for c in chunks:
        m = re.match(pattern, c.id)
        if m:
            out.add(m.group(1))
    return out


def _common_checks(chunks, key: str, short: str) -> None:
    from compliance_qa.parse import MAX_CHARS

    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c.regulation == key
        assert c.text.strip(), c.id
        assert "\xa0" not in c.text and "  " not in c.text, c.id
        if c.kind == "article":
            n = re.match(rf"^{key}:art_(\d+)", c.id).group(1)
            assert re.fullmatch(rf"{re.escape(short)} Art\. {n}(\(\d+\))?", c.ref), (c.id, c.ref)
            assert c.title, c.id
        elif c.kind == "recital":
            assert c.ref == f"{short} Recital {c.id.split('rct_')[1]}"
            assert c.title == ""
        else:
            assert c.kind == "annex", c.id
            assert c.title, c.id
        if len(c.text) > MAX_CHARS:
            m = re.search(r":part(\d+)$", c.id)
            later_part = m is not None and int(m.group(1)) > 1
            body = c.text.split("\n", 1)[1] if later_part else c.text
            assert "\n" not in body, f"{c.id}: {len(c.text)} chars with several blocks"


def test_full_gdpr(gdpr_full):
    _common_checks(gdpr_full, "GDPR", "GDPR")
    assert {int(n) for n in _numbers(gdpr_full, r"^GDPR:art_(\d+)")} == set(range(1, 100))
    recital_ids = [c.id for c in gdpr_full if c.kind == "recital"]
    assert recital_ids == [f"GDPR:rct_{n}" for n in range(1, 174)]
    assert not [c for c in gdpr_full if c.kind == "annex"]
    kinds = [c.kind for c in gdpr_full]
    assert kinds == sorted(kinds, key=["recital", "article", "annex"].index)


def test_full_ai_act(ai_act_full):
    _common_checks(ai_act_full, "AI_ACT", "AI Act")
    assert {int(n) for n in _numbers(ai_act_full, r"^AI_ACT:art_(\d+)")} == set(range(1, 114))
    recital_ids = [c.id for c in ai_act_full if c.kind == "recital"]
    assert recital_ids == [f"AI_ACT:rct_{n}" for n in range(1, 181)]
    annexes = []
    for c in ai_act_full:
        if c.kind == "annex":
            roman = PART_SUFFIX.sub("", c.id).split("anx_")[1]
            if roman not in annexes:
                annexes.append(roman)
            assert c.ref == f"AI Act Annex {roman}"
    assert annexes == ROMAN
    kinds = [c.kind for c in ai_act_full]
    assert kinds == sorted(kinds, key=["recital", "article", "annex"].index)


def test_full_documents_article_order(gdpr_full, ai_act_full):
    for chunks, key in ((gdpr_full, "GDPR"), (ai_act_full, "AI_ACT")):
        seq = []
        for c in chunks:
            m = re.match(rf"^{key}:art_(\d+)", c.id)
            if m and (not seq or seq[-1] != int(m.group(1))):
                seq.append(int(m.group(1)))
        assert seq == sorted(seq)
        assert len(seq) == len(set(seq))


# --------------------------------------------------------------------------------------
# real models
# --------------------------------------------------------------------------------------


def _cos(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


ERASURE = (
    "GDPR Art. 17(1) Right to erasure\n1. The data subject shall have the right to obtain from the "
    "controller the erasure of personal data concerning him or her without undue delay."
)
TRANSPARENCY = (
    "AI Act Art. 50(1) Transparency obligations\n1. Providers shall ensure that AI systems "
    "intended to interact directly with natural persons are designed so that the persons "
    "concerned are informed that they are interacting with an AI system."
)


def test_fastembed_embedder_real_model():
    from compliance_qa.embed import FastEmbedEmbedder

    emb = FastEmbedEmbedder()
    assert emb.dim == 384
    q = emb.embed_query("Can a customer make us delete their personal data?")
    docs = emb.embed_documents([ERASURE, TRANSPARENCY])
    assert type(q) is list and len(q) == 384 and all(type(x) is float for x in q)
    assert len(docs) == 2 and all(len(d) == 384 for d in docs)
    assert _cos(q, docs[0]) > _cos(q, docs[1])


def test_fastembed_reranker_real_model():
    from compliance_qa.rerank import FastEmbedReranker

    scores = FastEmbedReranker().rerank(
        "Can a customer make us delete their personal data?", [TRANSPARENCY, ERASURE]
    )
    assert len(scores) == 2
    assert scores[1] > scores[0]
