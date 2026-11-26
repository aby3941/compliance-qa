"""Core value types shared by parsing, storage, retrieval and answering."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ARTICLE_PARAGRAPH = re.compile(r"^(.+ Art\. \d+)\(\d+\)$")


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of a regulation (a recital, article paragraph or annex part)."""

    id: str
    regulation: str
    kind: str
    ref: str
    title: str
    text: str
    url: str

    @property
    def search_text(self) -> str:
        """The text that is embedded, keyword-indexed and reranked."""
        heading = f"{self.ref} {self.title}" if self.title else self.ref
        return f"{heading}\n{self.text}"


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with the scores and ranks that placed it."""

    chunk: Chunk
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None
    rerank_score: float | None = None


def ref_base(ref: str) -> str:
    """Drop a trailing paragraph number from an article ref: "GDPR Art. 17(1)" -> "GDPR Art. 17"."""
    match = _ARTICLE_PARAGRAPH.match(ref)
    return match.group(1) if match else ref
