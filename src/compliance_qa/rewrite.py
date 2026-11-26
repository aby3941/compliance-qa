"""Rewrite a plain-English question into the regulations' own vocabulary for retrieval."""

from __future__ import annotations

import logging

from compliance_qa.llm import LLM, LLMError

logger = logging.getLogger(__name__)

REWRITE_SYSTEM_PROMPT = """You help search the text of two EU regulations, the GDPR and the EU AI Act.

Rewrite the user's question into 1 to 3 short search queries that use the vocabulary of the legal text itself, for example "data subject", "controller", "processor", "erasure", "supervisory authority", "high-risk AI system", "provider", "deployer". Each query is a phrase of 3 to 12 words, not a full sentence. If the question has more than one angle, cover each angle with its own query. Do not answer the question, and do not name article numbers unless the user did."""  # noqa: E501

REWRITE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["queries"],
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
}


class QueryRewriter:
    """Asks the LLM for up to `max_queries` search queries phrased like the legal text."""

    def __init__(self, llm: LLM, max_queries: int = 3):
        if max_queries <= 0:
            raise ValueError(f"max_queries must be at least 1, got {max_queries}")
        self.llm = llm
        self.max_queries = max_queries

    def rewrite(self, question: str) -> list[str]:
        """Cleaned rewrites of `question`; [] if the LLM fails, so retrieval uses the question."""
        try:
            data = self.llm.generate_json(REWRITE_SYSTEM_PROMPT, question, REWRITE_SCHEMA).data
        except LLMError as exc:
            logger.warning("Query rewriting failed; searching with the question only: %s", exc)
            return []
        return _clean(data.get("queries"), question)[: self.max_queries]


def _clean(items: object, question: str) -> list[str]:
    """Stripped, non-empty strings that differ from the question and from each other."""
    if not isinstance(items, list):
        return []
    seen = {question.strip().casefold()}
    queries: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        query = item.strip()
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            queries.append(query)
    return queries
