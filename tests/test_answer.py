"""§9 answer.py: prompt + schema, guardrails, QAService."""

from __future__ import annotations

import pytest

from compliance_qa.answer import (
    ANSWER_SCHEMA,
    SYSTEM_PROMPT,
    Answer,
    Citation,
    QAService,
    SourceRef,
    apply_guardrails,
    build_user_prompt,
    normalise_for_match,
    quote_matches,
)
from compliance_qa.llm import LLMError

NO_GROUNDED = "I couldn't find a grounded answer to this in the GDPR or AI Act text."
NO_SOURCES = "No relevant provisions were found for this question."

ERASURE_TEXT = (
    "1. The data subject shall have the right to obtain from the controller the erasure of "
    "personal data concerning him or her without undue delay and the controller shall have the "
    "obligation to erase personal data without undue delay where one of the following grounds "
    "applies:\n(a) the personal data are no longer necessary in relation to the purposes for "
    "which they were collected or otherwise processed;"
)
RECITAL_TEXT = (
    "A data subject should have the right to have personal data concerning him or her rectified "
    "and a ‘right to be forgotten’ where the retention of such data infringes this Regulation."
)


@pytest.fixture
def hits(make_chunk, make_hit):
    erasure = make_chunk(
        "GDPR:art_17:p1",
        "GDPR Art. 17(1)",
        title="Right to erasure (‘right to be forgotten’)",
        text=ERASURE_TEXT,
    )
    recital = make_chunk("GDPR:rct_65", "GDPR Recital 65", text=RECITAL_TEXT)
    return [
        make_hit(erasure, score=0.92, vector_rank=1, keyword_rank=2, rerank_score=0.92),
        make_hit(recital, score=0.41, vector_rank=3, keyword_rank=None, rerank_score=0.41),
    ]


# --------------------------------------------------------------------------------------
# prompt and schema
# --------------------------------------------------------------------------------------


def test_system_prompt_exact_text():
    assert SYSTEM_PROMPT == (
        "You answer questions about two EU regulations, the GDPR and the EU AI Act, for a "
        "compliance team.\n"
        "\n"
        "Use only the numbered sources in the user message. They are excerpts of the official "
        "legal text. Do not use outside knowledge, even if you know the answer.\n"
        "\n"
        "Rules:\n"
        "- End every factual sentence in the answer with one or more citation markers such as "
        "[2] or [1][3], pointing to the sources that support it.\n"
        '- For each source you cite, add an entry to "citations" with the source number and a '
        "short quote (under 300 characters) copied word for word from that source.\n"
        '- If the sources do not contain the answer, set "answerable" to false, leave '
        '"citations" empty, and use "answer" to say briefly what is missing. Do not guess.\n'
        "- If the question is only partly covered, answer the covered part and say what is not "
        "covered.\n"
        "- Write plain English for a business reader: 2 to 6 sentences, no preamble.\n"
        '- Name provisions the way a lawyer would (for example "Article 17(1) GDPR") when that '
        "helps the reader."
    )


def test_answer_schema_exact():
    assert ANSWER_SCHEMA == {
        "type": "object",
        "additionalProperties": False,
        "required": ["answerable", "answer", "citations"],
        "properties": {
            "answerable": {"type": "boolean"},
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["source", "quote"],
                    "properties": {"source": {"type": "integer"}, "quote": {"type": "string"}},
                },
            },
        },
    }


def test_build_user_prompt_exact_format(hits):
    prompt = build_user_prompt("Can a customer make us delete their data?", hits)
    assert prompt == (
        "<sources>\n"
        '<source n="1" ref="GDPR Art. 17(1)" title="Right to erasure (‘right to be forgotten’)">\n'
        f"{ERASURE_TEXT}\n"
        "</source>\n"
        '<source n="2" ref="GDPR Recital 65" title="">\n'
        f"{RECITAL_TEXT}\n"
        "</source>\n"
        "</sources>\n"
        "\n"
        "Question: Can a customer make us delete their data?"
    )


def test_build_user_prompt_single_source(make_chunk, make_hit):
    hit = make_hit(
        make_chunk("AI_ACT:anx_III:part2", "AI Act Annex III", title="High-risk", text="T")
    )
    assert build_user_prompt("Q?", [hit]) == (
        '<sources>\n<source n="1" ref="AI Act Annex III" title="High-risk">\nT\n</source>\n'
        "</sources>\n\nQuestion: Q?"
    )


# --------------------------------------------------------------------------------------
# normalise_for_match / quote_matches
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("‘right’ to be ’forgotten‚ ′x", "'right' to be 'forgotten' 'x"),
        ("“quoted” „low″", '"quoted" "low"'),
        ("a–b c—d", "a-b c-d"),
        ("non\u00a0breaking", "non breaking"),
        ("  Mixed CASE\n\tand   Whitespace  ", "mixed case and whitespace"),
        ("Straße", "strasse"),
        ("", ""),
    ],
)
def test_normalise_for_match(raw, expected):
    assert normalise_for_match(raw) == expected


def test_quote_matches_exact_substring():
    assert quote_matches("the erasure of personal data concerning him or her", ERASURE_TEXT)


def test_quote_matches_ignores_case_whitespace_and_typography():
    source = "a ‘right to be forgotten’ where   the retention"
    assert quote_matches("A 'RIGHT to be forgotten' where the\nretention", source)
    assert quote_matches("a “right” – yes", 'A "Right" - YES')


def test_quote_matches_rejects_text_not_in_source():
    assert not quote_matches("the right to data portability", ERASURE_TEXT)


@pytest.mark.parametrize("sep", ["...", "…"])
def test_quote_matches_ellipsis_segments(sep):
    good = f"The data subject shall have the right {sep} without undue delay"
    assert quote_matches(good, ERASURE_TEXT)
    bad = f"The data subject shall have the right {sep} within one month"
    assert not quote_matches(bad, ERASURE_TEXT)
    assert quote_matches(f"{sep}erasure of personal data{sep}", ERASURE_TEXT)


@pytest.mark.parametrize("quote", ["", "   ", "...", "…", "... …", " ... "])
def test_quote_without_content_does_not_match(quote):
    assert quote_matches(quote, ERASURE_TEXT) is False


# --------------------------------------------------------------------------------------
# apply_guardrails
# --------------------------------------------------------------------------------------


def test_guardrails_happy_path(hits):
    raw = {
        "answerable": True,
        "answer": "Yes, they can ask for erasure [1]. The recitals say the same [2].",
        "citations": [
            {"source": 1, "quote": "the erasure of personal data concerning him or her"},
            {"source": 2, "quote": "a 'right to be forgotten'"},
        ],
    }
    answerable, answer, citations, guardrail = apply_guardrails(raw, hits)
    assert answerable is True
    assert answer == "Yes, they can ask for erasure [1]. The recitals say the same [2]."
    assert guardrail is None
    assert citations == [
        Citation(
            n=1,
            ref="GDPR Art. 17(1)",
            url=hits[0].chunk.url,
            quote="the erasure of personal data concerning him or her",
            quote_verified=True,
        ),
        Citation(
            n=2,
            ref="GDPR Recital 65",
            url=hits[1].chunk.url,
            quote="a 'right to be forgotten'",
            quote_verified=True,
        ),
    ]


def test_guardrails_quote_is_checked_against_its_own_source(hits):
    raw = {
        "answerable": True,
        "answer": "They must erase it [2].",
        # this quote exists in source 1, not in source 2
        "citations": [{"source": 2, "quote": "without undue delay"}],
    }
    answerable, answer, citations, guardrail = apply_guardrails(raw, hits)
    assert answerable is True
    assert guardrail is None
    assert len(citations) == 1
    assert citations[0].n == 2
    assert citations[0].ref == "GDPR Recital 65"
    assert citations[0].quote_verified is False


def test_guardrails_drop_invalid_source_numbers_and_markers(hits):
    raw = {
        "answerable": True,
        "answer": "Erasure applies [1][3]. Recital 65 agrees [2]. Made up [0]. Also this [7].",
        "citations": [
            {"source": 3, "quote": "x"},
            {"source": 1, "quote": "without undue delay"},
            {"source": 0, "quote": "y"},
            {"source": -1, "quote": "z"},
            {"source": 2, "quote": "not in the recital"},
        ],
    }
    answerable, answer, citations, guardrail = apply_guardrails(raw, hits)
    assert answerable is True
    assert guardrail is None
    assert answer == "Erasure applies [1]. Recital 65 agrees [2]. Made up. Also this."
    assert [(c.n, c.quote, c.quote_verified) for c in citations] == [
        (1, "without undue delay", True),
        (2, "not in the recital", False),
    ]


def test_guardrails_no_surviving_citation_downgrades(hits):
    raw = {
        "answerable": True,
        "answer": "Confident answer [5].",
        "citations": [{"source": 5, "quote": "anything"}, {"source": 9, "quote": "else"}],
    }
    assert apply_guardrails(raw, hits) == (False, NO_GROUNDED, [], "no_valid_citations")


def test_guardrails_answerable_without_citations_downgrades(hits):
    raw = {"answerable": True, "answer": "Trust me.", "citations": []}
    assert apply_guardrails(raw, hits) == (False, NO_GROUNDED, [], "no_valid_citations")


def test_guardrails_unanswerable_keeps_text_and_drops_citations(hits):
    raw = {
        "answerable": False,
        "answer": "The sources do not say how long a controller may keep CCTV footage.",
        "citations": [{"source": 1, "quote": "without undue delay"}],
    }
    assert apply_guardrails(raw, hits) == (
        False,
        "The sources do not say how long a controller may keep CCTV footage.",
        [],
        None,
    )


# --------------------------------------------------------------------------------------
# result models
# --------------------------------------------------------------------------------------


def test_answer_models_fields():
    src = SourceRef(n=1, id="GDPR:rct_1", ref="GDPR Recital 1", title="", url="u", score=0.5)
    cit = Citation(n=1, ref="GDPR Recital 1", url="u", quote="q", quote_verified=False)
    ans = Answer(
        question="q?",
        answerable=True,
        answer="a [1].",
        citations=[cit],
        sources=[src],
        backend="anthropic",
        model="m",
        retrieval_ms=3,
        generation_ms=4,
    )
    assert ans.guardrail is None
    dumped = ans.model_dump()
    assert set(dumped) == {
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
    assert dumped["sources"] == [
        {"n": 1, "id": "GDPR:rct_1", "ref": "GDPR Recital 1", "title": "", "url": "u", "score": 0.5}
    ]
    assert dumped["citations"] == [
        {"n": 1, "ref": "GDPR Recital 1", "url": "u", "quote": "q", "quote_verified": False}
    ]


# --------------------------------------------------------------------------------------
# QAService
# --------------------------------------------------------------------------------------

GOOD_RAW = {
    "answerable": True,
    "answer": "Yes, a data subject can demand erasure without undue delay [1].",
    "citations": [{"source": 1, "quote": "erasure of personal data concerning him or her"}],
}


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_service_rejects_empty_question(fakes, question):
    retriever = fakes.Retriever()
    llm = fakes.LLM(GOOD_RAW)
    with pytest.raises(ValueError):
        QAService(retriever, llm).ask(question)
    assert retriever.calls == []
    assert llm.calls == []


def test_service_no_hits_skips_llm(fakes):
    retriever = fakes.Retriever(hits=[])
    llm = fakes.LLM(GOOD_RAW)
    ans = QAService(retriever, llm).ask("What does the GDPR say about pizza toppings?")
    assert isinstance(ans, Answer)
    assert llm.calls == []
    assert ans.answerable is False
    assert ans.guardrail == "no_sources"
    assert ans.answer == NO_SOURCES
    assert ans.citations == []
    assert ans.sources == []
    assert ans.generation_ms == 0
    assert ans.model == ""
    assert isinstance(ans.retrieval_ms, int) and ans.retrieval_ms >= 0


def test_service_normal_path(fakes, hits):
    retriever = fakes.Retriever(hits=hits)
    llm = fakes.LLM(GOOD_RAW, model="claude-opus-5-5-20261101", name="anthropic")
    ans = QAService(retriever, llm).ask("  Can a customer make us delete their data?  ")

    question = "Can a customer make us delete their data?"
    assert [(c.query, c.k, c.regulation, c.mode) for c in retriever.calls] == [
        (question, 8, None, "hybrid_rerank")
    ]
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call.system == SYSTEM_PROMPT
    assert call.user == build_user_prompt(question, hits)
    assert call.schema == ANSWER_SCHEMA

    assert ans.question == question
    assert ans.answerable is True
    assert ans.answer == GOOD_RAW["answer"]
    assert ans.guardrail is None
    assert ans.citations == [
        Citation(
            n=1,
            ref="GDPR Art. 17(1)",
            url=hits[0].chunk.url,
            quote="erasure of personal data concerning him or her",
            quote_verified=True,
        )
    ]
    assert ans.sources == [
        SourceRef(
            n=1,
            id="GDPR:art_17:p1",
            ref="GDPR Art. 17(1)",
            title="Right to erasure (‘right to be forgotten’)",
            url=hits[0].chunk.url,
            score=0.92,
        ),
        SourceRef(
            n=2,
            id="GDPR:rct_65",
            ref="GDPR Recital 65",
            title="",
            url=hits[1].chunk.url,
            score=0.41,
        ),
    ]
    assert ans.backend == "anthropic"
    assert ans.model == "claude-opus-5-5-20261101"
    assert isinstance(ans.retrieval_ms, int) and ans.retrieval_ms >= 0
    assert isinstance(ans.generation_ms, int) and ans.generation_ms >= 0


def test_service_times_retrieval_and_generation_separately(fakes, hits, fake_clock):
    def retrieve(query, k, regulation, mode):
        fake_clock.advance(0.25)
        return hits

    def generate(system, user, schema):
        fake_clock.advance(1.5)
        return GOOD_RAW

    ans = QAService(fakes.Retriever(handler=retrieve), fakes.LLM(handler=generate)).ask("Erasure?")
    assert ans.retrieval_ms == 250
    assert ans.generation_ms == 1500


def test_service_passes_regulation_top_k_and_mode(fakes, hits):
    retriever = fakes.Retriever(hits=hits)
    QAService(retriever, fakes.LLM(GOOD_RAW), top_k=3, mode="hybrid").ask(
        "Is CV screening high-risk?", regulation="AI_ACT"
    )
    assert [(c.query, c.k, c.regulation, c.mode) for c in retriever.calls] == [
        ("Is CV screening high-risk?", 3, "AI_ACT", "hybrid")
    ]


def test_service_applies_guardrails(fakes, hits):
    raw = {"answerable": True, "answer": "Made up [4].", "citations": [{"source": 4, "quote": "q"}]}
    llm = fakes.LLM(raw, name="claude-code", model="claude-opus-5-5")
    ans = QAService(fakes.Retriever(hits=hits), llm).ask("Erasure?")
    assert ans.answerable is False
    assert ans.guardrail == "no_valid_citations"
    assert ans.answer == NO_GROUNDED
    assert ans.citations == []
    assert len(ans.sources) == 2
    assert ans.backend == "claude-code"
    assert ans.model == "claude-opus-5-5"


def test_service_unanswerable_model_reply(fakes, hits):
    raw = {
        "answerable": False,
        "answer": "The sources do not cover fines for cookies.",
        "citations": [],
    }
    ans = QAService(fakes.Retriever(hits=hits), fakes.LLM(raw)).ask("Cookie fines?")
    assert ans.answerable is False
    assert ans.guardrail is None
    assert ans.answer == "The sources do not cover fines for cookies."
    assert ans.citations == []
    assert [s.n for s in ans.sources] == [1, 2]


def test_service_llm_error_propagates(fakes, hits):
    llm = fakes.LLM(error=LLMError("upstream failed"))
    with pytest.raises(LLMError, match="upstream failed"):
        QAService(fakes.Retriever(hits=hits), llm).ask("Erasure?")


VALID_CITATION = {"source": 1, "quote": "without undue delay"}


@pytest.mark.parametrize(
    ("raw_answer", "expected"),
    [
        ("foo [9] bar [1].", "foo bar [1]."),
        ("Erasure applies [9], and here too [1].", "Erasure applies, and here too [1]."),
        ("Erasure applies [9][1].", "Erasure applies [1]."),
        ("Erasure applies [1][9].", "Erasure applies [1]."),
        ("Erasure applies [2][0][1].", "Erasure applies [2][1]."),
        ("Erasure applies [1]; see also [12].", "Erasure applies [1]; see also."),
    ],
)
def test_guardrails_marker_tidying(hits, raw_answer, expected):
    raw = {"answerable": True, "answer": raw_answer, "citations": [VALID_CITATION]}
    answerable, answer, citations, guardrail = apply_guardrails(raw, hits)
    assert answerable is True
    assert guardrail is None
    assert answer == expected
    assert [c.n for c in citations] == [1]


def test_guardrails_unanswerable_text_is_kept_as_given_even_with_markers(hits):
    text = "The sources [1] do not say how long CCTV footage may be kept [9]."
    raw = {"answerable": False, "answer": text, "citations": [VALID_CITATION]}
    assert apply_guardrails(raw, hits) == (False, text, [], None)
