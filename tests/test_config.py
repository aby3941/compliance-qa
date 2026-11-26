"""§11 config.py (Settings.from_env) and wiring.py (build_reranker)."""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path

import pytest

from compliance_qa import config
from compliance_qa.config import Settings

ENV_NAMES = [
    "DATABASE_URL",
    "DATA_DIR",
    "LLM_BACKEND",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_EFFORT",
    "CLAUDE_CODE_MODEL",
    "CLAUDE_BIN",
    "EMBED_MODEL",
    "RERANK_MODEL",
    "MODEL_CACHE_DIR",
    "TOP_K",
    "RETRIEVAL_MODE",
    "REWRITE_TIMEOUT_S",
]


def test_settings_defaults():
    s = Settings()
    assert s.database_url == "postgresql://cqa:cqa@localhost:5433/cqa"
    assert s.data_dir == Path("data")
    assert s.llm_backend == "auto"
    assert s.anthropic_api_key is None
    assert s.anthropic_model == "claude-opus-5-5"
    assert s.anthropic_effort == "medium"
    assert s.claude_code_model == "opus"
    assert s.claude_bin == "claude"
    assert s.embed_model == "BAAI/bge-small-en-v1.5"
    assert s.rerank_model == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert s.model_cache_dir is None
    assert s.top_k == 8
    assert s.retrieval_mode == "hybrid_rerank"
    assert s.rewrite_timeout_s == 30.0


def test_settings_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Settings().top_k = 3  # type: ignore[misc]


def test_from_env_empty_mapping_gives_defaults():
    assert Settings.from_env({}) == Settings()


def test_from_env_mapping_is_used_as_is(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://from-os-environ/x")
    monkeypatch.setenv("TOP_K", "99")
    s = Settings.from_env({})
    assert s.database_url == "postgresql://cqa:cqa@localhost:5433/cqa"
    assert s.top_k == 8


def test_from_env_reads_every_variable():
    env = {
        "DATABASE_URL": "postgresql://u:p@db:5432/prod",
        "DATA_DIR": "/srv/cqa-data",
        "LLM_BACKEND": "claude-code",
        "ANTHROPIC_API_KEY": "sk-ant-test",
        "ANTHROPIC_MODEL": "claude-sonnet-5",
        "ANTHROPIC_EFFORT": "high",
        "CLAUDE_CODE_MODEL": "sonnet",
        "CLAUDE_BIN": "/usr/local/bin/claude",
        "EMBED_MODEL": "BAAI/bge-base-en-v1.5",
        "RERANK_MODEL": "Xenova/ms-marco-MiniLM-L-12-v2",
        "MODEL_CACHE_DIR": "/tmp/models",
        "TOP_K": "12",
        "RETRIEVAL_MODE": "multi_query_rerank",
        "REWRITE_TIMEOUT_S": "12.5",
    }
    assert Settings.from_env(env) == Settings(
        database_url="postgresql://u:p@db:5432/prod",
        data_dir=Path("/srv/cqa-data"),
        llm_backend="claude-code",
        anthropic_api_key="sk-ant-test",
        anthropic_model="claude-sonnet-5",
        anthropic_effort="high",
        claude_code_model="sonnet",
        claude_bin="/usr/local/bin/claude",
        embed_model="BAAI/bge-base-en-v1.5",
        rerank_model="Xenova/ms-marco-MiniLM-L-12-v2",
        model_cache_dir="/tmp/models",
        top_k=12,
        retrieval_mode="multi_query_rerank",
        rewrite_timeout_s=12.5,
    )


def test_from_env_types():
    s = Settings.from_env({"DATA_DIR": "relative/dir", "TOP_K": "5"})
    assert isinstance(s.data_dir, Path)
    assert s.data_dir == Path("relative/dir")
    assert s.top_k == 5
    assert isinstance(s.top_k, int)


def test_from_env_empty_strings_count_as_unset():
    env = {name: "" for name in ENV_NAMES if name != "RERANK_MODEL"}
    s = Settings.from_env(env)
    assert s == Settings()
    assert s.anthropic_api_key is None
    assert s.model_cache_dir is None
    assert s.top_k == 8
    assert s.llm_backend == "auto"


def test_from_env_empty_rerank_model_disables_reranking():
    assert Settings.from_env({"RERANK_MODEL": ""}).rerank_model == ""
    assert Settings.from_env({}).rerank_model == "Xenova/ms-marco-MiniLM-L-6-v2"


@pytest.fixture
def isolated_environ(monkeypatch):
    """Make every settings variable absent (and restored after the test)."""
    for name in ENV_NAMES:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    return monkeypatch


@pytest.fixture
def fake_dotenv(isolated_environ):
    """Replace python-dotenv so from_env(None) sees a fake .env file instead of a real one."""
    import dotenv
    import dotenv.main

    monkeypatch = isolated_environ
    file_values = {
        "DATABASE_URL": "postgresql://from-dotenv/db",
        "CLAUDE_BIN": "/dotenv/claude",
        "TOP_K": "3",
    }
    calls: list[dict] = []

    def fake_load_dotenv(*args, **kwargs):
        calls.append(kwargs)
        override = bool(kwargs.get("override", False))
        for key, value in file_values.items():
            if override or key not in os.environ:
                monkeypatch.setenv(key, value)
        return True

    def fake_dotenv_values(*args, **kwargs):
        return dict(file_values)

    def fake_find_dotenv(*args, **kwargs):
        return "/fake/.env"

    for module in (dotenv, dotenv.main, config):
        monkeypatch.setattr(module, "load_dotenv", fake_load_dotenv, raising=False)
        monkeypatch.setattr(module, "dotenv_values", fake_dotenv_values, raising=False)
        monkeypatch.setattr(module, "find_dotenv", fake_find_dotenv, raising=False)
    return calls


def test_from_env_none_reads_os_environ(fake_dotenv, monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-env")
    monkeypatch.setenv("RERANK_MODEL", "")
    s = Settings.from_env()
    assert s.llm_backend == "anthropic"
    assert s.anthropic_api_key == "sk-from-env"
    assert s.rerank_model == ""


def test_from_env_none_loads_dotenv_without_overriding_real_env(fake_dotenv, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://real-env/db")
    s = Settings.from_env(None)
    assert s.database_url == "postgresql://real-env/db"  # real env wins
    assert s.claude_bin == "/dotenv/claude"  # only in .env
    assert s.top_k == 3
    for kwargs in fake_dotenv:
        assert not kwargs.get("override", False)


# --------------------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------------------


def test_build_reranker_returns_none_when_disabled():
    from compliance_qa.wiring import build_reranker

    assert build_reranker(Settings(rerank_model="")) is None


def test_build_reranker_returns_lazy_fastembed_reranker(monkeypatch):
    import fastembed.rerank.cross_encoder as ce

    from compliance_qa import rerank
    from compliance_qa.rerank import FastEmbedReranker
    from compliance_qa.wiring import build_reranker

    loads: list[str] = []

    class Exploding:
        def __init__(self, *args, **kwargs):
            loads.append("loaded")
            raise AssertionError("model must not be loaded by build_reranker")

    monkeypatch.setattr(ce, "TextCrossEncoder", Exploding)
    monkeypatch.setattr(rerank, "TextCrossEncoder", Exploding, raising=False)
    reranker = build_reranker(Settings())
    assert isinstance(reranker, FastEmbedReranker)
    assert loads == []


def test_from_env_retrieval_mode():
    assert Settings.from_env({"RETRIEVAL_MODE": "multi_query_rerank"}).retrieval_mode == (
        "multi_query_rerank"
    )
    assert Settings.from_env({"RETRIEVAL_MODE": ""}).retrieval_mode == "hybrid_rerank"
    assert Settings.from_env({}).retrieval_mode == "hybrid_rerank"


def test_from_env_rewrite_timeout():
    s = Settings.from_env({"REWRITE_TIMEOUT_S": "7"})
    assert s.rewrite_timeout_s == 7.0
    assert isinstance(s.rewrite_timeout_s, float)
    assert Settings.from_env({"REWRITE_TIMEOUT_S": "0.25"}).rewrite_timeout_s == 0.25
    assert Settings.from_env({"REWRITE_TIMEOUT_S": ""}).rewrite_timeout_s == 30.0
    assert Settings.from_env({}).rewrite_timeout_s == 30.0


# --------------------------------------------------------------------------------------
# .env.example (§14, §17)
# --------------------------------------------------------------------------------------

ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


def _env_example_values() -> dict[str, str]:
    values = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip()
    return values


def test_env_example_documents_every_section_11_and_15_setting():
    values = _env_example_values()
    names = set(ENV_NAMES) - {"REWRITE_TIMEOUT_S"}
    assert names <= set(values), sorted(names - set(values))
    assert values["ANTHROPIC_API_KEY"] == ""


def test_env_example_documents_the_rewrite_timeout():
    # §14 asks for every setting in .env.example; §17 adds REWRITE_TIMEOUT_S to Settings
    assert "REWRITE_TIMEOUT_S" in _env_example_values()


def test_env_example_recommends_multi_query_but_code_default_stays_hybrid_rerank():
    assert _env_example_values()["RETRIEVAL_MODE"] == "multi_query_rerank"
    comments = " ".join(
        line
        for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
        if line.startswith("#")
    )
    assert re.search(r"extra\s+(LLM|Claude|model)\s+call", " ".join(comments.split()), re.I)
    assert Settings().retrieval_mode == "hybrid_rerank"
    assert Settings.from_env({}).retrieval_mode == "hybrid_rerank"
