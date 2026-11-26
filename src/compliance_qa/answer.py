"""Grounded answering: prompt Claude with retrieved provisions, then verify its citations."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from time import perf_counter

from pydantic import BaseModel

from compliance_qa.llm import LLM
from compliance_qa.models import Hit
from compliance_qa.retrieve import Retriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You answer questions about two EU regulations, the GDPR and the EU AI Act, for a compliance team.

Use only the numbered sources in the user message. They are excerpts of the official legal text. Do not use outside knowledge, even if you know the answer.

Rules:
- End every factual sentence in the answer with one or more citation markers such as [2] or [1][3], pointing to the sources that support it.
- For each source you cite, add an entry to "citations" with the source number and a short quote (under 300 characters) copied word for word from that source.
- If the sources do not contain the answer, set "answerable" to false, leave "citations" empty, and use "answer" to say briefly what is missing. Do not guess.
- If the question is only partly covered, answer the covered part and say what is not covered.
- Write plain English for a business reader: 2 to 6 sentences, no preamble.
- Name provisions the way a lawyer would (for example "Article 17(1) GDPR") when that helps the reader."""  # noqa: E501

ANSWER_SCHEMA = {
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

NO_SOURCES_ANSWER = "No relevant provisions were found for this question."
NO_GROUNDED_ANSWER = "I couldn't find a grounded answer to this in the GDPR or AI Act text."

_TYPOGRAPHY = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "′": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "″": '"',
        "–": "-",
        "—": "-",
        "\u00a0": " ",  # no-break space
    }
)
# An elided part of a quote: "...", "…", optionally in square brackets as in "[…]".
_ELLIPSIS = re.compile(r"\[?(?:\.\.\.|…)\]?")
_MARKER = re.compile(r"( ?)\[(\d+)\]")
# Characters after a removed marker that make the space before it redundant.
_CLOSING = frozenset(".,;:!?)")


# --------------------------------------------------------------------------------------
# result models
# --------------------------------------------------------------------------------------


class SourceRef(BaseModel):
    n: int
    id: str
    ref: str
    title: str
    url: str
    score: float


class Citation(BaseModel):
    n: int
    ref: str
    url: str
    quote: str
    quote_verified: bool


class Answer(BaseModel):
    question: str
    answerable: bool
    answer: str
    citations: list[Citation]
    sources: list[SourceRef]
    guardrail: str | None = None  # None | "no_sources" | "no_valid_citations"
    backend: str
    model: str
    retrieval_ms: int
    generation_ms: int


# --------------------------------------------------------------------------------------
# prompt
# --------------------------------------------------------------------------------------


def format_source(n: int, hit: Hit) -> str:
    """One numbered source block, as the model sees it."""
    chunk = hit.chunk
    return f'<source n="{n}" ref="{chunk.ref}" title="{chunk.title}">\n{chunk.text}\n</source>\n'


def build_user_prompt(question: str, hits: Sequence[Hit]) -> str:
    sources = "".join(format_source(n, hit) for n, hit in enumerate(hits, start=1))
    return f"<sources>\n{sources}</sources>\n\nQuestion: {question}"


# --------------------------------------------------------------------------------------
# guardrails
# --------------------------------------------------------------------------------------


def normalise_for_match(text: str) -> str:
    """Fold typography, case and whitespace so a quote can be compared with its source."""
    return " ".join(text.translate(_TYPOGRAPHY).casefold().split())


def quote_matches(quote: str, source_text: str) -> bool:
    """True if every non-empty segment between ellipses occurs in the source text."""
    segments = [s for s in map(normalise_for_match, _ELLIPSIS.split(quote)) if s]
    if not segments:
        return False
    source = normalise_for_match(source_text)
    return all(segment in source for segment in segments)


def apply_guardrails(
    raw: dict, hits: Sequence[Hit]
) -> tuple[bool, str, list[Citation], str | None]:
    """Keep only citations to real sources, verify their quotes, and refuse ungrounded answers.

    Returns (answerable, answer, citations, guardrail).
    """
    answer = str(raw.get("answer", ""))
    if not raw.get("answerable"):
        return False, answer, [], None
    citations = [
        _citation(n, str(item.get("quote", "")), hits[n - 1])
        for item in raw.get("citations") or []
        if (n := _valid_source_number(item.get("source"), len(hits))) is not None
    ]
    if not citations:
        return False, NO_GROUNDED_ANSWER, [], "no_valid_citations"
    return True, _strip_invalid_markers(answer, len(hits)), citations, None


def _valid_source_number(value: object, n_sources: int) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= n_sources:
        return value
    return None


def _citation(n: int, quote: str, hit: Hit) -> Citation:
    return Citation(
        n=n,
        ref=hit.chunk.ref,
        url=hit.chunk.url,
        quote=quote,
        quote_verified=quote_matches(quote, hit.chunk.text),
    )


def _strip_invalid_markers(answer: str, n_sources: int) -> str:
    def replace(match: re.Match[str]) -> str:
        if _valid_source_number(int(match.group(2)), n_sources) is not None:
            return match.group(0)
        following = answer[match.end() : match.end() + 1]
        space_is_redundant = following == "" or following.isspace() or following in _CLOSING
        return "" if space_is_redundant else match.group(1)

    return _MARKER.sub(replace, answer)


# --------------------------------------------------------------------------------------
# service
# --------------------------------------------------------------------------------------


class QAService:
    """Retrieve provisions, ask the LLM for a cited answer, and check the citations."""

    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 8, mode: str = "hybrid_rerank"):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.mode = mode

    def ask(self, question: str, regulation: str | None = None) -> Answer:
        return self.ask_with_hits(question, regulation)[0]

    def ask_with_hits(
        self, question: str, regulation: str | None = None
    ) -> tuple[Answer, list[Hit]]:
        """Like `ask`, but also returns the retrieved hits the answer was based on."""
        question = question.strip()
        if not question:
            raise ValueError("The question is empty")

        started = perf_counter()
        hits = self.retriever.search(question, k=self.top_k, regulation=regulation, mode=self.mode)
        retrieval_ms = _elapsed_ms(started)
        if self.mode == "multi_query_rerank":
            # The retriever records the question plus its rewrites; log only the rewrites, never
            # the question itself.
            rewrites = getattr(self.retriever, "last_queries", [])[1:]
            logger.info("ask: query rewrites=%s", rewrites)
        if not hits:
            logger.info("ask: no sources found (retrieval_ms=%d)", retrieval_ms)
            answer = Answer(
                question=question,
                answerable=False,
                answer=NO_SOURCES_ANSWER,
                citations=[],
                sources=[],
                guardrail="no_sources",
                backend=self.llm.name,
                model="",
                retrieval_ms=retrieval_ms,
                generation_ms=0,
            )
            return answer, hits

        started = perf_counter()
        result = self.llm.generate_json(
            SYSTEM_PROMPT, build_user_prompt(question, hits), ANSWER_SCHEMA
        )
        generation_ms = _elapsed_ms(started)
        answerable, text, citations, guardrail = apply_guardrails(result.data, hits)
        logger.info(
            "ask: backend=%s model=%s sources=%d answerable=%s guardrail=%s citations=%d "
            "verified=%d retrieval_ms=%d generation_ms=%d input_tokens=%s output_tokens=%s",
            self.llm.name,
            result.model,
            len(hits),
            answerable,
            guardrail,
            len(citations),
            sum(c.quote_verified for c in citations),
            retrieval_ms,
            generation_ms,
            result.input_tokens,
            result.output_tokens,
        )
        answer = Answer(
            question=question,
            answerable=answerable,
            answer=text,
            citations=citations,
            sources=[
                SourceRef(
                    n=n,
                    id=hit.chunk.id,
                    ref=hit.chunk.ref,
                    title=hit.chunk.title,
                    url=hit.chunk.url,
                    score=hit.score,
                )
                for n, hit in enumerate(hits, start=1)
            ],
            guardrail=guardrail,
            backend=self.llm.name,
            model=result.model,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )
        return answer, hits


def _elapsed_ms(started: float) -> int:
    return round((perf_counter() - started) * 1000)
