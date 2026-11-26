"""§10 evals.py: metrics helpers, retrieval eval, answer eval (+ judge), markdown output."""

from __future__ import annotations

import json
import re

import pytest

from compliance_qa.answer import QAService
from compliance_qa.evals import (
    JUDGE_SYSTEM_PROMPT,
    format_answer_markdown,
    format_retrieval_markdown,
    hit_at_k,
    load_jsonl,
    reciprocal_rank,
    run_answer_eval,
    run_retrieval_eval,
)
from compliance_qa.llm import LLMError
from compliance_qa.retrieve import MODES

# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def test_load_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id": "a", "question": "Q1?", "expected": ["GDPR Art. 17"], "regulation": null}\n'
        "\n"
        "   \n"
        '{"id": "b", "question": "Q2?", "expected": [], "regulation": "AI_ACT"}\n'
        "\n",
        encoding="utf-8",
    )
    assert load_jsonl(path) == [
        {"id": "a", "question": "Q1?", "expected": ["GDPR Art. 17"], "regulation": None},
        {"id": "b", "question": "Q2?", "expected": [], "regulation": "AI_ACT"},
    ]


def test_load_jsonl_reads_utf8(tmp_path):
    path = tmp_path / "u.jsonl"
    path.write_text('{"id": "q", "question": "‘right to be forgotten’?"}\n', encoding="utf-8")
    assert load_jsonl(path)[0]["question"] == "‘right to be forgotten’?"


def test_hit_at_k_uses_ref_base_on_both_sides():
    refs = ["GDPR Art. 4", "GDPR Recital 65", "GDPR Art. 17(1)"]
    assert hit_at_k(refs, ["GDPR Art. 17"], 3) is True
    assert hit_at_k(refs, ["GDPR Art. 17"], 2) is False
    assert hit_at_k(refs, ["GDPR Art. 17(3)"], 3) is True
    assert hit_at_k(refs, ["GDPR Recital 65"], 2) is True
    assert hit_at_k(refs, ["GDPR Art. 4"], 1) is True


def test_hit_at_k_is_not_prefix_matching():
    assert hit_at_k(["GDPR Art. 17(1)", "GDPR Art. 10"], ["GDPR Art. 1"], 10) is False
    assert hit_at_k(["AI Act Art. 50(1)"], ["AI Act Art. 5"], 10) is False
    assert hit_at_k(["GDPR Recital 65"], ["GDPR Recital 6"], 10) is False
    assert hit_at_k(["AI Act Annex III"], ["AI Act Annex I"], 10) is False


def test_hit_at_k_empty_inputs():
    assert hit_at_k([], ["GDPR Art. 17"], 5) is False
    assert hit_at_k(["GDPR Art. 17(1)"], [], 5) is False


def test_reciprocal_rank():
    refs = ["GDPR Art. 4", "GDPR Art. 6(1)", "GDPR Art. 17(2)", "GDPR Art. 17(1)"]
    assert reciprocal_rank(refs, ["GDPR Art. 17"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(refs, ["GDPR Art. 4"]) == 1.0
    assert reciprocal_rank(refs, ["GDPR Art. 1"]) == 0.0
    assert reciprocal_rank(refs, ["GDPR Art. 17"], k=2) == 0.0
    assert reciprocal_rank(refs, ["GDPR Art. 6", "GDPR Art. 17"]) == 0.5


def test_reciprocal_rank_default_k_is_10():
    refs = [f"GDPR Art. {n}" for n in range(20, 29)]  # 9 misses
    assert reciprocal_rank(refs + ["GDPR Art. 17(1)"], ["GDPR Art. 17"]) == pytest.approx(0.1)
    assert reciprocal_rank(refs + ["GDPR Art. 30", "GDPR Art. 17(1)"], ["GDPR Art. 17"]) == 0.0


# --------------------------------------------------------------------------------------
# run_retrieval_eval
# --------------------------------------------------------------------------------------

RETRIEVAL_CASES = [
    {
        "id": "r1",
        "question": "Right to erasure?",
        "expected": ["GDPR Art. 17"],
        "regulation": "GDPR",
    },
    {
        "id": "r2",
        "question": "Banned AI practices?",
        "expected": ["AI Act Art. 5"],
        "regulation": "AI_ACT",
    },
    {
        "id": "r3",
        "question": "Subject matter of the GDPR?",
        "expected": ["GDPR Art. 1"],
        "regulation": None,
    },
]

FILLER = [f"GDPR Recital {n}" for n in range(100, 120)]

RESULTS = {
    "vector": {
        "Right to erasure?": ["GDPR Art. 17(1)", "GDPR Art. 4"],
        "Banned AI practices?": ["AI Act Art. 50(1)", "AI Act Art. 6(2)", "AI Act Art. 5(1)"],
        # all of these start with "GDPR Art. 1" but none IS Art. 1; Art. 1 itself is 11th
        "Subject matter of the GDPR?": [
            "GDPR Art. 17(1)",
            "GDPR Art. 10",
            "GDPR Art. 11(2)",
            "GDPR Art. 12(1)",
            "GDPR Art. 13(1)",
            "GDPR Art. 14(1)",
            "GDPR Art. 15(1)",
            "GDPR Art. 16",
            "GDPR Art. 18(1)",
            "GDPR Art. 19",
            "GDPR Art. 1(1)",
        ],
    },
    "keyword": {
        "Right to erasure?": ["GDPR Art. 4", "GDPR Art. 17(3)"],
        "Banned AI practices?": [
            "AI Act Art. 1(1)",
            "AI Act Art. 2(1)",
            "AI Act Art. 3",
            "AI Act Art. 4",
            "AI Act Art. 5(2)",
        ],
        "Subject matter of the GDPR?": FILLER[:9] + ["GDPR Art. 1(2)"],
    },
}


@pytest.fixture
def eval_retriever(fakes, make_chunk, make_hit):
    def handler(query, k, regulation, mode):
        refs = RESULTS.get(mode, RESULTS["vector"])[query]
        return [
            make_hit(make_chunk(f"X:c_{i}", ref), score=1.0 - i / 100) for i, ref in enumerate(refs)
        ]

    return fakes.Retriever(handler=handler)


def test_run_retrieval_eval_report(eval_retriever):
    report = run_retrieval_eval(eval_retriever, RETRIEVAL_CASES, modes=("vector", "keyword"))

    assert report["n"] == 3
    assert set(report["modes"]) == {"vector", "keyword"}
    assert report["modes"]["vector"] == {
        "hit@1": 0.333,
        "hit@3": 0.667,
        "hit@5": 0.667,
        "hit@10": 0.667,
        "mrr@10": 0.444,
    }
    assert report["modes"]["keyword"] == {
        "hit@1": 0.0,
        "hit@3": 0.333,
        "hit@5": 0.667,
        "hit@10": 1.0,
        "mrr@10": 0.267,
    }
    assert report["misses"]["vector"] == ["r3"]
    assert report["misses"].get("keyword", []) == []
    json.dumps(report)


def test_run_retrieval_eval_searches_once_per_case_and_mode_with_max_k(eval_retriever):
    run_retrieval_eval(eval_retriever, RETRIEVAL_CASES, modes=("vector", "keyword"))
    calls = sorted((c.query, c.mode, c.k, c.regulation) for c in eval_retriever.calls)
    assert calls == sorted(
        (case["question"], mode, 10, case["regulation"])
        for case in RETRIEVAL_CASES
        for mode in ("vector", "keyword")
    )


def test_run_retrieval_eval_defaults_to_all_modes(eval_retriever):
    report = run_retrieval_eval(eval_retriever, RETRIEVAL_CASES)
    assert set(report["modes"]) == set(MODES)
    assert {c.mode for c in eval_retriever.calls} == set(MODES)
    assert len(eval_retriever.calls) == len(MODES) * len(RETRIEVAL_CASES)
    for mode in MODES:
        assert set(report["modes"][mode]) == {"hit@1", "hit@3", "hit@5", "hit@10", "mrr@10"}
        for value in report["modes"][mode].values():
            assert 0.0 <= value <= 1.0


# --------------------------------------------------------------------------------------
# run_answer_eval (real QAService over a fake retriever + fake LLM, fake clock)
# --------------------------------------------------------------------------------------

T17 = (
    "1. The data subject shall have the right to obtain from the controller the erasure of "
    "personal data."
)
T_R65 = "A data subject should have the right to have personal data rectified."
T50 = "3. Deployers of an emotion recognition system shall inform the natural persons exposed."
T5 = "1. The following AI practices shall be prohibited: emotion inference in the workplace."
T99_1 = "1. This Regulation shall enter into force on the twentieth day."
T99_2 = "2. It shall apply from 25 May 2018."
T_R1 = "The protection of natural persons in relation to the processing of personal data."
T_X = "Member States shall lay down the rules on penalties for zebras."
T_Y = "The Board shall be composed of the head of one supervisory authority of each Member State."

ANSWER_CASES = [
    {
        "id": "a1",
        "question": "Can a customer make us delete their data?",
        "expect_answerable": True,
        "expected": ["GDPR Art. 17"],
    },
    {
        "id": "a2",
        "question": "Is emotion recognition at work banned?",
        "expect_answerable": True,
        "expected": ["AI Act Art. 5"],
    },
    {
        "id": "a3",
        "question": "When did the GDPR start to apply?",
        "expect_answerable": True,
        "expected": ["GDPR Art. 99"],
    },
    {
        "id": "a4",
        "question": "Does a small firm need a DPO?",
        "expect_answerable": True,
        "expected": ["GDPR Art. 37"],
    },
    {
        "id": "a5",
        "question": "What is the capital of France?",
        "expect_answerable": False,
        "expected": [],
    },
    {
        "id": "a6",
        "question": "Who won the 2022 World Cup?",
        "expect_answerable": False,
        "expected": [],
    },
    {
        "id": "a7",
        "question": "Explain Article 22 GDPR.",
        "expect_answerable": True,
        "expected": ["GDPR Art. 22"],
    },
]


def _scenario(make_chunk, make_hit):
    """question -> (hits, retrieval seconds, raw answer | exception, generation seconds)."""

    def h(id_, ref, text):
        return make_hit(make_chunk(id_, ref, text=text), score=0.5)

    return {
        "Can a customer make us delete their data?": (
            [
                h("GDPR:art_17:p1", "GDPR Art. 17(1)", T17),
                h("GDPR:rct_65", "GDPR Recital 65", T_R65),
            ],
            0.125,
            {
                "answerable": True,
                "answer": "Yes, they can demand erasure [1][2].",
                "citations": [
                    {"source": 1, "quote": "the erasure of personal data"},
                    {"source": 2, "quote": "this text is not in recital 65"},
                ],
            },
            0.5,
        ),
        "Is emotion recognition at work banned?": (
            [
                h("AI_ACT:art_50:p3", "AI Act Art. 50(3)", T50),
                h("AI_ACT:art_5:p1:part1", "AI Act Art. 5(1)", T5),
            ],
            0.125,
            {
                "answerable": True,
                "answer": "Deployers must inform people [1].",
                "citations": [{"source": 1, "quote": "shall inform the natural persons exposed"}],
            },
            0.125,
        ),
        "When did the GDPR start to apply?": (
            [
                h("GDPR:art_99:p1", "GDPR Art. 99(1)", T99_1),
                h("GDPR:art_99:p2", "GDPR Art. 99(2)", T99_2),
            ],
            0.25,
            {
                "answerable": True,
                "answer": (
                    "It entered into force on the twentieth day [1] and applies from "
                    "25 May 2018 [2]."
                ),
                "citations": [
                    {"source": 1, "quote": "shall enter into force on the twentieth day"},
                    {"source": 2, "quote": "It shall apply from 25 May 2018."},
                ],
            },
            1.0,
        ),
        "Does a small firm need a DPO?": ([], 0.375, None, 0.0),
        "What is the capital of France?": (
            [h("GDPR:rct_1", "GDPR Recital 1", T_R1)],
            0.125,
            {"answerable": False, "answer": "The sources do not cover this.", "citations": []},
            0.375,
        ),
        "Who won the 2022 World Cup?": (
            [
                h("GDPR:art_84:p1", "GDPR Art. 84(1)", T_X),
                h("GDPR:art_68:p3", "GDPR Art. 68(3)", T_Y),
            ],
            0.25,
            {
                "answerable": True,
                "answer": "Argentina [1][2].",
                "citations": [
                    {"source": 1, "quote": "Argentina won"},
                    {"source": 2, "quote": "on penalties"},
                ],
            },
            0.75,
        ),
        "Explain Article 22 GDPR.": (
            [h("GDPR:art_22:p1", "GDPR Art. 22(1)", "1. Automated decisions.")],
            0.125,
            LLMError("backend exploded"),
            0.25,
        ),
    }


@pytest.fixture
def answer_service(fakes, make_chunk, make_hit, fake_clock):
    scenario = _scenario(make_chunk, make_hit)

    def retrieve(query, k, regulation, mode):
        hits, seconds, _, _ = scenario[query]
        fake_clock.advance(seconds)
        return hits

    def generate(system, user, schema):
        question = user.rsplit("Question: ", 1)[1].strip()
        _, _, raw, seconds = scenario[question]
        fake_clock.advance(seconds)
        return raw

    retriever = fakes.Retriever(handler=retrieve)
    llm = fakes.LLM(handler=generate, name="fake", model="fake-model")
    return QAService(retriever, llm)


def test_run_answer_eval_metrics(answer_service):
    report = run_answer_eval(answer_service, ANSWER_CASES)

    assert report["n"] == 7
    m = report["metrics"]
    assert m["answer_rate"] == 0.6  # a1, a2, a3 answered of a1, a2, a3, a4, a7
    assert m["refusal_rate"] == 0.5  # a5 refused, a6 answered
    assert m["citation_accuracy"] == 0.667  # a1, a3 right; a2 cites Art. 50, not Art. 5
    assert m["quote_verified_rate"] == 0.571  # 4 of 7 citations verified
    assert m["latency_p50_ms"] == 500  # nearest rank over [250, 375, 500, 625, 1000, 1250]
    assert m["latency_p95_ms"] == 1250
    assert m["errors"] == 1


def test_run_answer_eval_cases(answer_service):
    report = run_answer_eval(answer_service, ANSWER_CASES)
    cases = report["cases"]
    assert [c["id"] for c in cases] == [c["id"] for c in ANSWER_CASES]
    assert "backend exploded" in json.dumps(cases[6])
    assert "backend exploded" not in json.dumps(cases[:6])
    assert "no_sources" in json.dumps(cases[3])
    assert "AI Act Art. 50" in json.dumps(cases[1])
    json.dumps(report)


def test_run_answer_eval_quote_rate_is_none_without_citations(answer_service):
    cases = [c for c in ANSWER_CASES if c["id"] in ("a4", "a5")]
    report = run_answer_eval(answer_service, cases)
    assert report["n"] == 2
    assert report["metrics"]["quote_verified_rate"] is None
    assert report["metrics"]["errors"] == 0
    assert report["metrics"]["refusal_rate"] == 1.0
    assert report["metrics"]["answer_rate"] == 0.0


def test_run_answer_eval_with_judge(answer_service, fakes):
    verdicts = {
        "Can a customer make us delete their data?": "supported",
        "Is emotion recognition at work banned?": "unsupported",
        "When did the GDPR start to apply?": "supported",
        "Who won the 2022 World Cup?": "supported",
    }

    def judge_handler(system, user, schema):
        for question, verdict in verdicts.items():
            if question in user:
                return {"verdict": verdict, "reason": "checked"}
        return {"verdict": "unsupported", "reason": "unexpected call"}

    judge = fakes.LLM(handler=judge_handler, name="judge", model="judge-model")
    report = run_answer_eval(answer_service, ANSWER_CASES, judge=judge)

    assert report["metrics"]["faithfulness"] == 0.75

    judged = {q for q in verdicts if any(q in call.user for call in judge.calls)}
    assert judged == set(verdicts)
    for call in judge.calls:
        assert call.system == JUDGE_SYSTEM_PROMPT
        schema = call.schema
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == {"verdict", "reason"}
        assert set(schema["properties"]["verdict"]["enum"]) == {
            "supported",
            "partially_supported",
            "unsupported",
        }
        assert schema["properties"]["reason"]["type"] == "string"
        if "required" in schema:
            assert set(schema["required"]) == {"verdict", "reason"}

    def call_for(question):
        return next(c for c in judge.calls if question in c.user)

    q1 = call_for("Can a customer make us delete their data?")
    assert "Yes, they can demand erasure [1][2]." in q1.user
    assert T17 in q1.user and T_R65 in q1.user
    q3 = call_for("When did the GDPR start to apply?")
    assert T99_1 in q3.user and T99_2 in q3.user
    q6 = call_for("Who won the 2022 World Cup?")
    assert T_X in q6.user and T_Y in q6.user

    by_id = {c["id"]: json.dumps(c) for c in report["cases"]}
    assert '"supported"' in by_id["a1"]
    assert "unsupported" in by_id["a2"]


def test_judge_system_prompt_is_short_paragraph():
    assert isinstance(JUDGE_SYSTEM_PROMPT, str)
    assert 50 < len(JUDGE_SYSTEM_PROMPT) < 1200
    assert "\n\n" not in JUDGE_SYSTEM_PROMPT.strip()


# --------------------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------------------


def _table_rows(markdown: str) -> list[list[str]]:
    rows = []
    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def _is_separator(row: list[str]) -> bool:
    return all(re.fullmatch(r":?-{3,}:?", cell) for cell in row)


def test_format_retrieval_markdown():
    report = {
        "n": 3,
        "modes": {
            "vector": {"hit@1": 0.333, "hit@3": 0.667, "hit@5": 1.0, "hit@10": 1.0, "mrr@10": 0.5},
            "hybrid": {"hit@1": 0.0, "hit@3": 0.25, "hit@5": 0.875, "hit@10": 0.9, "mrr@10": 0.417},
        },
        "misses": {"vector": [], "hybrid": ["c2"]},
    }
    md = format_retrieval_markdown(report)
    rows = _table_rows(md)
    header = next(r for r in rows if "hit@1" in r)
    assert _is_separator(rows[rows.index(header) + 1])
    cols = {name: header.index(name) for name in ("hit@1", "hit@3", "hit@5", "hit@10", "MRR@10")}
    assert cols["hit@1"] < cols["hit@3"] < cols["hit@5"] < cols["hit@10"] < cols["MRR@10"]

    def row_for(mode):
        matches = [r for r in rows if mode in r]
        assert len(matches) == 1, (mode, matches)
        return matches[0]

    def cell(row, name):
        return row[cols[name]].rstrip("%").strip()

    vector, hybrid = row_for("vector"), row_for("hybrid")
    assert [cell(vector, c) for c in ("hit@1", "hit@3", "hit@5", "hit@10")] == [
        "33.3",
        "66.7",
        "100.0",
        "100.0",
    ]
    assert cell(vector, "MRR@10") == "0.500"
    assert [cell(hybrid, c) for c in ("hit@1", "hit@3", "hit@5", "hit@10")] == [
        "0.0",
        "25.0",
        "87.5",
        "90.0",
    ]
    assert cell(hybrid, "MRR@10") == "0.417"


def test_format_answer_markdown_is_a_table():
    report = {
        "n": 2,
        "metrics": {
            "answer_rate": 0.5,
            "refusal_rate": 1.0,
            "citation_accuracy": 1.0,
            "quote_verified_rate": None,
            "latency_p50_ms": 120,
            "latency_p95_ms": 480,
            "errors": 0,
        },
        "cases": [
            {"id": "a1", "answerable": True},
            {"id": "a2", "answerable": False},
        ],
    }
    md = format_answer_markdown(report)
    assert isinstance(md, str)
    rows = _table_rows(md)
    assert len(rows) >= 3
    assert any(_is_separator(r) for r in rows)


# --------------------------------------------------------------------------------------
# additional cases
# --------------------------------------------------------------------------------------


def test_run_retrieval_eval_custom_ks_names_mrr_after_the_search_depth(eval_retriever):
    report = run_retrieval_eval(
        eval_retriever, RETRIEVAL_CASES, modes=("vector", "keyword"), ks=(1, 3)
    )

    assert {c.k for c in eval_retriever.calls} == {3}
    # MRR is computed over the max(ks) = 3 results fetched and named mrr@3 (§10)
    assert report["modes"]["vector"] == {"hit@1": 0.333, "hit@3": 0.667, "mrr@3": 0.444}
    # keyword: r1 at rank 2; r2 (rank 5) and r3 (rank 10) fall outside the 3 results fetched
    assert report["modes"]["keyword"] == {"hit@1": 0.0, "hit@3": 0.333, "mrr@3": 0.167}
    assert report["misses"]["vector"] == ["r3"]
    assert report["misses"]["keyword"] == ["r2", "r3"]


def test_run_answer_eval_judge_error_is_recorded_and_the_loop_continues(answer_service, fakes):
    def judge_handler(system, user, schema):
        if "Can a customer make us delete their data?" in user:
            return LLMError("judge overloaded")
        if "Who won the 2022 World Cup?" in user:
            return {"verdict": "unsupported", "reason": "made up"}
        return {"verdict": "supported", "reason": "ok"}

    judge = fakes.LLM(handler=judge_handler, name="judge", model="judge-model")
    report = run_answer_eval(answer_service, ANSWER_CASES, judge=judge)

    assert report["n"] == 7
    assert [c["id"] for c in report["cases"]] == [c["id"] for c in ANSWER_CASES]
    judged = {
        q
        for q in (
            "Can a customer make us delete their data?",
            "Is emotion recognition at work banned?",
            "When did the GDPR start to apply?",
            "Who won the 2022 World Cup?",
        )
        if any(q in call.user for call in judge.calls)
    }
    assert len(judged) == 4  # cases after the failing one were still judged
    by_id = {c["id"]: json.dumps(c) for c in report["cases"]}
    assert "judge overloaded" in by_id["a1"]
    assert "judge overloaded" not in "".join(v for k, v in by_id.items() if k != "a1")

    # a1's verdict is None: none of the judge's verdict values was recorded for it
    for verdict in ("supported", "partially_supported", "unsupported"):
        assert f'"{verdict}"' not in by_id["a1"]
    assert '"supported"' in by_id["a2"]

    m = report["metrics"]
    # a judge LLMError is not an ask error: only a7 (whose ask raised) counts (§10)
    assert m["errors"] == 1
    # a1 is answered but the judge did not mark it supported: 2 of 4 answered cases supported
    assert m["faithfulness"] == 0.5
    # the answer itself is unaffected by the judge failing
    assert m["answer_rate"] == 0.6
    assert m["citation_accuracy"] == 0.667
    assert m["quote_verified_rate"] == 0.571
    json.dumps(report)
