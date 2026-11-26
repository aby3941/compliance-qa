"""Runtime settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

# Settings whose env value is not a plain string.
_CONVERTERS: dict[str, Callable[[str], Any]] = {
    "data_dir": Path,
    "top_k": int,
    "rewrite_timeout_s": float,
}
# Settings where an empty string is a real value rather than "unset".
_EMPTY_IS_VALUE = frozenset({"rerank_model"})


@dataclass(frozen=True)
class Settings:
    """Every field is read from the env variable with the upper-cased field name."""

    database_url: str = "postgresql://cqa:cqa@localhost:5433/cqa"
    data_dir: Path = Path("data")
    llm_backend: str = "auto"  # auto | anthropic | claude-code
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "medium"
    claude_code_model: str = "opus"
    claude_bin: str = "claude"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # "" disables reranking
    model_cache_dir: str | None = None
    top_k: int = 8
    retrieval_mode: str = "hybrid_rerank"  # or multi_query_rerank (one extra LLM call)
    rewrite_timeout_s: float = 30.0  # cap on the optional query-rewrite call

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Read settings from `env`, or from os.environ after loading `.env` (never overriding)."""
        if env is None:
            load_dotenv(find_dotenv(usecwd=True), override=False)
            env = os.environ
        values: dict[str, Any] = {}
        for field in fields(cls):
            raw = env.get(field.name.upper())
            if raw is None or (raw == "" and field.name not in _EMPTY_IS_VALUE):
                continue
            values[field.name] = _CONVERTERS.get(field.name, str)(raw)
        return cls(**values)
