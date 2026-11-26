"""§15.1 rewrite.py: QueryRewriter (prompt, schema, one call, cleaning rules, error handling)."""

from __future__ import annotations

import logging

import pytest

from compliance_qa.llm import LLMError
from compliance_qa.rewrite import REWRITE_SCHEMA, REWRITE_SYSTEM_PROMPT, QueryRewriter

QUESTION = "How do I fix my wrong address?"


def test_rewrite_system_prompt_exact_text():
    assert REWRITE_SYSTEM_PROMPT == (
        "You help search the text of two EU regulations, the GDPR and the EU AI Act.\n"
        "\n"
        "Rewrite the user's question into 1 to 3 short search queries that use the vocabulary of "
        'the legal text itself, for example "data subject", "controller", "processor", '
        '"erasure", "supervisory authority", "high-risk AI system", "provider", "deployer". '
        "Each query is a phrase of 3 to 12 words, not a full sentence. If the question has more "
        "than one angle, cover each angle with its own query. Do not answer the question, and do "
        "not name article numbers unless the user did."
    )


def test_rewrite_schema_exact():
    assert REWRITE_SCHEMA == {
        "type": "object",
        "additionalProperties": False,
        "required": ["queries"],
        "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    }


def test_rewrite_makes_exactly_one_call_with_prompt_question_and_schema(fakes):
    llm = fakes.LLM(
        {"queries": ["rectification of inaccurate personal data", "right to rectification"]}
    )
    assert QueryRewriter(llm).rewrite(QUESTION) == [
        "rectification of inaccurate personal data",
        "right to rectification",
    ]
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call.system == REWRITE_SYSTEM_PROMPT
    assert call.user == QUESTION
    assert call.schema == REWRITE_SCHEMA


def test_rewrite_cleaning_rules_in_order(fakes):
    question = "How do I delete my data?"
    llm = fakes.LLM(
        {
            "queries": [
                42,  # not a string
                "  right to erasure  ",  # stripped
                None,  # not a string
                "",  # empty
                "   ",  # empty after stripping
                "  how DO i delete my DATA?  ",  # equals the question (case-insensitive, stripped)
                "Right To Erasure",  # case-insensitive duplicate of the first kept item
                {"q": "dict"},  # not a string
                ["nested"],  # not a string
                "controller obligation to erase personal data",
                "erasure without undue delay",
                "fourth query that is cut by max_queries",
            ]
        }
    )
    assert QueryRewriter(llm).rewrite(question) == [
        "right to erasure",
        "controller obligation to erase personal data",
        "erasure without undue delay",
    ]


def test_rewrite_max_queries_applies_after_dedup_and_question_drop(fakes):
    question = "Erasure?"
    llm = fakes.LLM(
        {"queries": ["Alpha query", "alpha QUERY", " erasure? ", "Beta query", "Gamma query"]}
    )
    # deduplicating / dropping first leaves 3 distinct queries, all of which fit
    assert QueryRewriter(llm, max_queries=3).rewrite(question) == [
        "Alpha query",
        "Beta query",
        "Gamma query",
    ]


def test_rewrite_max_queries_limits_and_defaults_to_three(fakes):
    data = {"queries": ["q one", "q two", "q three", "q four", "q five"]}
    assert QueryRewriter(fakes.LLM(data)).rewrite(QUESTION) == ["q one", "q two", "q three"]
    assert QueryRewriter(fakes.LLM(data), max_queries=1).rewrite(QUESTION) == ["q one"]
    assert QueryRewriter(fakes.LLM(data), max_queries=5).rewrite(QUESTION) == data["queries"]


def test_rewrite_question_comparison_strips_both_sides(fakes):
    llm = fakes.LLM({"queries": ["delete MY data", "erasure of personal data"]})
    assert QueryRewriter(llm).rewrite("  Delete my data  ") == ["erasure of personal data"]


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"other": ["x"]},
        {"queries": None},
        {"queries": "right to erasure, rectification"},
        {"queries": {"0": "right to erasure"}},
        {"queries": 3},
        {"queries": []},
        {"queries": [1, None, "", "  "]},
    ],
)
def test_rewrite_missing_non_list_or_empty_queries_give_empty_list(fakes, data):
    assert QueryRewriter(fakes.LLM(data)).rewrite(QUESTION) == []


def test_rewrite_llm_error_returns_empty_list_and_logs_a_warning(fakes, caplog):
    llm = fakes.LLM(error=LLMError("rate limited"))
    with caplog.at_level(logging.DEBUG):
        assert QueryRewriter(llm).rewrite(QUESTION) == []
    assert len(llm.calls) == 1
    assert any(r.levelno == logging.WARNING for r in caplog.records), caplog.records


@pytest.mark.parametrize(
    "error", [RuntimeError("bug"), ValueError("bad"), KeyError("k")], ids=lambda e: type(e).__name__
)
def test_rewrite_other_exceptions_propagate(fakes, error):
    with pytest.raises(type(error)):
        QueryRewriter(fakes.LLM(error=error)).rewrite(QUESTION)


@pytest.mark.parametrize("max_queries", [0, -1, -5])
def test_rewriter_rejects_non_positive_max_queries(fakes, max_queries):
    llm = fakes.LLM({"queries": ["x y z"]})
    with pytest.raises(ValueError):
        QueryRewriter(llm, max_queries=max_queries)
    assert llm.calls == []


def test_rewriter_accepts_max_queries_of_one(fakes):
    assert QueryRewriter(fakes.LLM({"queries": ["a b c", "d e f"]}), max_queries=1).rewrite(
        QUESTION
    ) == ["a b c"]
