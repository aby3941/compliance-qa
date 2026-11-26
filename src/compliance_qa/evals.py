"""Offline evaluation: retrieval quality per search mode, and end-to-end answer quality."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from compliance_qa.answer import Answer, QAService, format_source
from compliance_qa.llm import LLM, LLMError
from compliance_qa.models import Hit, ref_base
from compliance_qa.retrieve import MODES, Retriever

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = (
    "You check answers about EU law for faithfulness. Go through the answer claim by claim and "
    "decide whether each claim is fully supported by the given source texts alone, ignoring "
    'anything you know from elsewhere. The verdict is "supported" if every claim is supported, '
    '"partially_supported" if only some are, and "unsupported" if the main claims are not. '
    "Give a one-sentence reason and reply only in the given JSON schema."
)

JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "reason"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["supported", "partially_supported", "unsupported"],
        },
        "reason": {"type": "string"},
    },
}


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def hit_at_k(refs: Sequence[str], expected: Sequence[str], k: int) -> bool:
    wanted = {ref_base(e) for e in expected}
    return any(ref_base(ref) in wanted for ref in refs[:k])


def reciprocal_rank(refs: Sequence[str], expected: Sequence[str], k: int = 10) -> float:
    wanted = {ref_base(e) for e in expected}
    for position, ref in enumerate(refs[:k], start=1):
        if ref_base(ref) in wanted:
            return 1.0 / position
    return 0.0


def _share(numerator: float, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def _mean(values: Sequence[float]) -> float | None:
    return _share(sum(values), len(values))


def _nearest_rank(values: Iterable[int], percentile: float) -> int | None:
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


# --------------------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------------------


def run_retrieval_eval(
    retriever: Retriever,
    cases: Sequence[dict],
    modes: Sequence[str] = MODES,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict:
    """Search every case once per mode and report hit@k and MRR (fractions, 3 decimals)."""
    max_k = max(ks)
    report: dict[str, Any] = {"n": len(cases), "modes": {}, "misses": {}}
    for mode in modes:
        ranked = [
            (_retrieved_refs(retriever, case, mode, max_k), case["expected"]) for case in cases
        ]
        metrics: dict[str, float | None] = {
            f"hit@{k}": _mean([hit_at_k(refs, expected, k) for refs, expected in ranked])
            for k in ks
        }
        metrics[f"mrr@{max_k}"] = _mean(
            [reciprocal_rank(refs, expected, max_k) for refs, expected in ranked]
        )
        report["modes"][mode] = metrics
        report["misses"][mode] = [
            case["id"]
            for case, (refs, expected) in zip(cases, ranked, strict=True)
            if not hit_at_k(refs, expected, max_k)
        ]
        logger.info("retrieval eval %s: %s", mode, metrics)
    return report


def _retrieved_refs(retriever: Retriever, case: dict, mode: str, k: int) -> list[str]:
    hits = retriever.search(case["question"], k=k, regulation=case.get("regulation"), mode=mode)
    return [hit.chunk.ref for hit in hits]


# --------------------------------------------------------------------------------------
# answers
# --------------------------------------------------------------------------------------


def run_answer_eval(service: QAService, cases: Sequence[dict], judge: LLM | None = None) -> dict:
    """Ask every question and report answer, refusal, citation and latency metrics."""
    records = [_answer_case(service, case, judge) for case in cases]
    return {"n": len(cases), "metrics": _answer_metrics(cases, records, judge), "cases": records}


def _answer_case(service: QAService, case: dict, judge: LLM | None) -> dict:
    record: dict[str, Any] = {
        "id": case["id"],
        "question": case["question"],
        "expect_answerable": case["expect_answerable"],
        "expected": case["expected"],
    }
    try:
        answer, hits = service.ask_with_hits(case["question"])
    except LLMError as exc:
        logger.warning("answer eval %s failed: %s", case["id"], exc)
        return {
            **record,
            "answerable": None,
            "guardrail": None,
            "answer": None,
            "cited": [],
            "quote_verified": [],
            "latency_ms": None,
            "error": str(exc),
        }
    record.update(
        answerable=answer.answerable,
        guardrail=answer.guardrail,
        answer=answer.answer,
        cited=[ref_base(c.ref) for c in answer.citations],
        quote_verified=[c.quote_verified for c in answer.citations],
        latency_ms=answer.retrieval_ms + answer.generation_ms,
        error=None,
    )
    if judge is not None and answer.answerable:
        record.update(_judge(judge, answer, hits))
    logger.info(
        "answer eval %s: answerable=%s guardrail=%s cited=%s latency_ms=%s",
        case["id"],
        answer.answerable,
        answer.guardrail,
        record["cited"],
        record["latency_ms"],
    )
    return record


def _judge(judge: LLM, answer: Answer, hits: Sequence[Hit]) -> dict:
    cited = sorted({c.n for c in answer.citations})
    sources = "".join(format_source(n, hits[n - 1]) for n in cited)
    user = (
        f"Question: {answer.question}\n\nAnswer: {answer.answer}\n\n<sources>\n{sources}</sources>"
    )
    try:
        data = judge.generate_json(JUDGE_SYSTEM_PROMPT, user, JUDGE_SCHEMA).data
    except LLMError as exc:
        logger.warning("judge failed for %r: %s", answer.question, exc)
        return {"verdict": None, "judge_reason": None, "judge_error": str(exc)}
    return {"verdict": data.get("verdict"), "judge_reason": data.get("reason")}


def _answer_metrics(cases: Sequence[dict], records: Sequence[dict], judge: LLM | None) -> dict:
    in_scope = [(c, r) for c, r in zip(cases, records, strict=True) if c["expect_answerable"]]
    out_of_scope = [r for c, r in zip(cases, records, strict=True) if not c["expect_answerable"]]
    answered_in_scope = [(c, r) for c, r in in_scope if r["answerable"]]
    flags = [flag for r in records for flag in r["quote_verified"]]
    metrics: dict[str, Any] = {
        "answer_rate": _share(len(answered_in_scope), len(in_scope)),
        "refusal_rate": _share(
            sum(r["answerable"] is False for r in out_of_scope), len(out_of_scope)
        ),
        "citation_accuracy": _share(
            sum(_cites_expected(c, r) for c, r in answered_in_scope), len(answered_in_scope)
        ),
        "quote_verified_rate": _share(sum(flags), len(flags)),
        "latency_p50_ms": _nearest_rank(_latencies(records), 50),
        "latency_p95_ms": _nearest_rank(_latencies(records), 95),
        "errors": sum(r["error"] is not None for r in records),
    }
    if judge is not None:
        answered = [r for r in records if r["answerable"]]
        metrics["faithfulness"] = _share(
            sum(r.get("verdict") == "supported" for r in answered), len(answered)
        )
    return metrics


def _cites_expected(case: dict, record: dict) -> bool:
    return bool(set(record["cited"]) & {ref_base(e) for e in case["expected"]})


def _latencies(records: Sequence[dict]) -> list[int]:
    return [r["latency_ms"] for r in records if r["latency_ms"] is not None]


# --------------------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_retrieval_markdown(report: dict) -> str:
    modes: dict[str, dict] = report["modes"]
    columns = list(next(iter(modes.values()), {}))

    def cell(column: str, value: float | None) -> str:
        if column.startswith("mrr"):
            return "n/a" if value is None else f"{value:.3f}"
        return _percent(value)

    header = ["Mode", *(c.upper() if c.startswith("mrr") else c for c in columns)]
    rows = ([mode, *(cell(c, metrics[c]) for c in columns)] for mode, metrics in modes.items())
    return _table(header, rows)


def _milliseconds(value: int | None) -> str:
    return "n/a" if value is None else f"{value} ms"


_ANSWER_ROWS: tuple[tuple[str, str, Callable[[Any], str]], ...] = (
    ("answer_rate", "Answer rate (in-scope questions answered)", _percent),
    ("refusal_rate", "Refusal rate (out-of-scope questions declined)", _percent),
    ("citation_accuracy", "Citation accuracy (answers citing an expected provision)", _percent),
    ("quote_verified_rate", "Verified quotes (quote found in the cited source)", _percent),
    ("faithfulness", "Faithfulness (judge: fully supported)", _percent),
    ("latency_p50_ms", "Latency p50", _milliseconds),
    ("latency_p95_ms", "Latency p95", _milliseconds),
    ("errors", "Errors", str),
)


def format_answer_markdown(report: dict) -> str:
    metrics = report["metrics"]
    rows = [["Questions", str(report["n"])]]
    rows += [[label, fmt(metrics[key])] for key, label, fmt in _ANSWER_ROWS if key in metrics]
    return _table(["Metric", "Value"], rows)
