"""HTTP API and the one-page UI."""

from __future__ import annotations

import threading
from collections.abc import Callable
from importlib.resources import files
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, StringConstraints

from compliance_qa import __version__
from compliance_qa.answer import Answer, QAService
from compliance_qa.config import Settings
from compliance_qa.llm import LLMError
from compliance_qa.retrieve import Mode
from compliance_qa.sources import RegulationKey
from compliance_qa.wiring import build_service

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


class AskRequest(BaseModel):
    question: Question
    regulation: RegulationKey | None = None


class SearchHit(BaseModel):
    id: str
    ref: str
    title: str
    url: str
    text: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    rerank_score: float | None


class SearchResponse(BaseModel):
    hits: list[SearchHit]


def _default_service() -> QAService:
    return build_service(Settings.from_env())


def create_app(service_factory: Callable[[], QAService] | None = None) -> FastAPI:
    """Build the app. The service is created on the first request that needs it."""
    app = FastAPI(title="Compliance Q&A", version=__version__)
    factory = service_factory or _default_service
    lock = threading.Lock()
    app.state.service = None
    index_html = (files("compliance_qa") / "static" / "index.html").read_text(encoding="utf-8")

    def get_service(request: Request) -> QAService:
        state = request.app.state
        with lock:
            if state.service is None:
                state.service = factory()
            return state.service

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return index_html

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> Answer:
        try:
            return get_service(request).ask(body.question, regulation=body.regulation)
        except LLMError as exc:
            raise HTTPException(502, f"The language model failed: {exc}") from exc

    @app.get("/search")
    def search(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=500)],
        k: Annotated[int, Query(ge=1, le=20)] = 8,
        regulation: RegulationKey | None = None,
        mode: Mode = "hybrid_rerank",
    ) -> SearchResponse:
        hits = get_service(request).retriever.search(q, k=k, regulation=regulation, mode=mode)
        return SearchResponse(
            hits=[
                SearchHit(
                    id=hit.chunk.id,
                    ref=hit.chunk.ref,
                    title=hit.chunk.title,
                    url=hit.chunk.url,
                    text=hit.chunk.text,
                    score=hit.score,
                    vector_rank=hit.vector_rank,
                    keyword_rank=hit.keyword_rank,
                    rerank_score=hit.rerank_score,
                )
                for hit in hits
            ]
        )

    return app
