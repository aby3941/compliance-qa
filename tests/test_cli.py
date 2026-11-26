"""§12.2 cli.py: `main(argv)` with the wiring replaced by fakes (no network, DB or models)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from compliance_qa import api, cli, config, sources, wiring
from compliance_qa import llm as llm_mod
from compliance_qa.answer import QAService
from compliance_qa.cli import main
from compliance_qa.config import Settings
from compliance_qa.llm import LLMError
from compliance_qa.parse import parse_regulation
from compliance_qa.sources import SOURCES, raw_path

GOOD_RAW = {
    "answerable": True,
    "answer": "Yes, they can ask for erasure without undue delay [1].",
    "citations": [{"source": 1, "quote": "erasure of personal data"}],
}


def _patch(monkeypatch, name: str, value) -> None:
    """Patch a wiring function both where it is defined and where cli may have imported it."""
    monkeypatch.setattr(wiring, name, value)
    monkeypatch.setattr(cli, name, value, raising=False)


@pytest.fixture
def env(monkeypatch, tmp_path, fakes, make_chunk, make_hit):
    settings = Settings(data_dir=tmp_path / "data")
    monkeypatch.setattr(config.Settings, "from_env", classmethod(lambda cls, env=None: settings))

    def refs_hits():
        return [
            make_hit(
                make_chunk(
                    "GDPR:art_17:p1",
                    "GDPR Art. 17(1)",
                    title="Right to erasure",
                    text=(
                        "1. The data subject shall have the right to obtain the erasure of "
                        "personal data."
                    ),
                ),
                score=0.9,
                vector_rank=1,
            ),
            make_hit(
                make_chunk(
                    "GDPR:rct_65", "GDPR Recital 65", text="A data subject should have the right."
                ),
                score=0.4,
            ),
        ]

    retriever = fakes.Retriever(handler=lambda q, k, regulation, mode: refs_hits())
    llm = fakes.LLM(GOOD_RAW, name="fake", model="fake-model")
    service = QAService(retriever, llm)
    embedder = fakes.Embedder()
    store = fakes.Store()
    built = {"store_dim": []}

    def build_store(s, dim):
        built["store_dim"].append(dim)
        return store

    _patch(monkeypatch, "build_retriever", lambda s: retriever)
    _patch(monkeypatch, "build_service", lambda s: service)
    _patch(monkeypatch, "build_embedder", lambda s: embedder)
    _patch(monkeypatch, "build_store", build_store)
    _patch(monkeypatch, "build_reranker", lambda s: None)

    return SimpleNamespace(
        settings=settings,
        retriever=retriever,
        llm=llm,
        service=service,
        embedder=embedder,
        store=store,
        built=built,
        tmp=tmp_path,
    )


# --------------------------------------------------------------------------------------
# search / ask
# --------------------------------------------------------------------------------------


def test_search_defaults(env, capsys):
    assert main(["search", "right to erasure"]) == 0
    out = capsys.readouterr().out
    call = env.retriever.calls[-1]
    assert (call.query, call.k, call.regulation, call.mode) == (
        "right to erasure",
        8,
        None,
        "hybrid_rerank",
    )
    assert "GDPR Art. 17(1)" in out and "GDPR Recital 65" in out
    assert out.index("GDPR Art. 17(1)") < out.index("GDPR Recital 65")


def test_search_options(env, capsys):
    assert (
        main(["search", "high-risk", "-k", "3", "--mode", "keyword", "--regulation", "AI_ACT"]) == 0
    )
    call = env.retriever.calls[-1]
    assert (call.query, call.k, call.regulation, call.mode) == ("high-risk", 3, "AI_ACT", "keyword")


def test_ask_prints_answer(env, capsys):
    assert main(["ask", "Can a customer make us delete their data?", "--regulation", "GDPR"]) == 0
    out = capsys.readouterr().out
    assert GOOD_RAW["answer"] in out
    call = env.retriever.calls[-1]
    assert (call.query, call.regulation) == ("Can a customer make us delete their data?", "GDPR")
    assert len(env.llm.calls) == 1


def test_ask_json_prints_answer_json(env, capsys):
    assert main(["ask", "Can a customer make us delete their data?", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["answer"] == GOOD_RAW["answer"]
    assert data["answerable"] is True
    assert data["citations"][0]["ref"] == "GDPR Art. 17(1)"
    assert data["citations"][0]["quote_verified"] is True
    assert [s["n"] for s in data["sources"]] == [1, 2]
    assert data["backend"] == "fake"
    assert env.retriever.calls[-1].regulation is None


# --------------------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------------------


def test_eval_retrieval_writes_json_and_markdown(env, capsys):
    cases = env.tmp / "retrieval.jsonl"
    cases.write_text(
        '{"id": "r1", "question": "Right to erasure?", "expected": ["GDPR Art. 17"], '
        '"regulation": "GDPR"}\n'
        "\n"
        '{"id": "r2", "question": "Subject matter?", "expected": ["GDPR Art. 1"], '
        '"regulation": null}\n',
        encoding="utf-8",
    )
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    assert main(["eval", "retrieval", "--cases", str(cases), "--out", str(out_dir)]) == 0

    report = json.loads((out_dir / "retrieval.json").read_text(encoding="utf-8"))
    assert report["n"] == 2
    assert report["modes"]["vector"]["hit@1"] == 0.5
    assert report["misses"]["vector"] == ["r2"]
    md = (out_dir / "retrieval.md").read_text(encoding="utf-8")
    assert "MRR@10" in md and "hit@1" in md
    assert md.strip() in capsys.readouterr().out
    assert {c.k for c in env.retriever.calls} == {10}


def test_eval_answers_writes_json_and_markdown(env, capsys):
    cases = env.tmp / "answers.jsonl"
    cases.write_text(
        '{"id": "a1", "question": "Can they delete my data?", "expect_answerable": true, '
        '"expected": ["GDPR Art. 17"]}\n'
        '{"id": "a2", "question": "Capital of France?", "expect_answerable": false, '
        '"expected": []}\n',
        encoding="utf-8",
    )
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    assert main(["eval", "answers", "--cases", str(cases), "--out", str(out_dir)]) == 0

    report = json.loads((out_dir / "answers.json").read_text(encoding="utf-8"))
    assert report["n"] == 2
    assert [c["id"] for c in report["cases"]] == ["a1", "a2"]
    assert report["metrics"]["answer_rate"] == 1.0
    assert report["metrics"]["refusal_rate"] == 0.0
    assert report["metrics"]["citation_accuracy"] == 1.0
    md = (out_dir / "answers.md").read_text(encoding="utf-8")
    assert "|" in md
    assert md.strip() in capsys.readouterr().out


# --------------------------------------------------------------------------------------
# download / ingest
# --------------------------------------------------------------------------------------

FIXTURE_FOR = {"GDPR": "gdpr_excerpt.xhtml", "AI_ACT": "ai_act_excerpt.xhtml"}


@pytest.fixture
def fake_download(monkeypatch, fixtures_dir):
    calls: list[SimpleNamespace] = []

    def download(source, data_dir, *, force=False, client=None):
        calls.append(SimpleNamespace(key=source.key, data_dir=data_dir, force=force))
        path = raw_path(data_dir, source)
        if force or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fixtures_dir / FIXTURE_FOR[source.key], path)
        return path

    monkeypatch.setattr(sources, "download", download)
    monkeypatch.setattr(cli, "download", download, raising=False)
    return calls


def test_download_command(env, fake_download):
    assert main(["download"]) == 0
    assert [(c.key, c.force) for c in fake_download] == [("GDPR", False), ("AI_ACT", False)]
    assert all(c.data_dir == env.settings.data_dir for c in fake_download)


def test_download_command_force(env, fake_download):
    assert main(["download", "--force"]) == 0
    assert [(c.key, c.force) for c in fake_download] == [("GDPR", True), ("AI_ACT", True)]


def _expected_chunks(fixtures_dir):
    out = []
    for src in SOURCES:
        out.extend(parse_regulation((fixtures_dir / FIXTURE_FOR[src.key]).read_bytes(), src))
    return out


def test_ingest_parses_embeds_and_upserts_everything(env, fake_download, fixtures_dir, capsys):
    assert main(["ingest"]) == 0
    captured = capsys.readouterr()

    expected = _expected_chunks(fixtures_dir)
    assert set(env.store.stored) == {c.id for c in expected}
    assert env.store.stored == {c.id: c for c in expected}
    for chunks, embeddings in env.store.upserts:
        assert len(chunks) == len(embeddings)
        assert all(len(e) == env.embedder.dim for e in embeddings)
    embedded = [t for batch in env.embedder.document_batches for t in batch]
    assert sorted(embedded) == sorted(c.search_text for c in expected)
    assert all(0 < len(batch) <= 64 for batch in env.embedder.document_batches)
    assert env.built["store_dim"] == [env.embedder.dim]
    assert env.store.reset_calls == 0

    assert captured.err.strip(), "ingest reports progress on stderr"

    n_gdpr = sum(1 for c in expected if c.regulation == "GDPR")
    n_ai = sum(1 for c in expected if c.regulation == "AI_ACT")
    assert str(n_gdpr) in captured.out
    assert str(n_ai) in captured.out
    # both raw files are present after ingest (downloaded when missing)
    for src in SOURCES:
        assert raw_path(env.settings.data_dir, src).exists()


def test_ingest_reset_resets_the_store(env, fake_download):
    assert main(["ingest", "--reset"]) == 0
    assert env.store.reset_calls == 1
    assert env.store.count() > 0


def test_ingest_uses_existing_files(env, fake_download, fixtures_dir):
    for src in SOURCES:
        path = raw_path(env.settings.data_dir, src)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixtures_dir / FIXTURE_FOR[src.key], path)
    assert main(["ingest"]) == 0
    assert all(not c.force for c in fake_download)
    assert env.store.count("GDPR") == sum(
        1 for c in _expected_chunks(fixtures_dir) if c.regulation == "GDPR"
    )


# --------------------------------------------------------------------------------------
# serve
# --------------------------------------------------------------------------------------


@pytest.fixture
def uvicorn_runs(monkeypatch):
    import uvicorn

    runs: list[tuple[tuple, dict]] = []
    original_run = uvicorn.run

    def fake_run(*args, **kwargs):
        runs.append((args, kwargs))

    def no_server(self, *args, **kwargs):
        raise AssertionError("tests must never start a real server")

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(uvicorn.Server, "run", no_server)
    if getattr(cli, "run", None) is original_run:
        monkeypatch.setattr(cli, "run", fake_run)
    return runs


def test_serve_runs_uvicorn_with_host_and_port(env, uvicorn_runs):
    assert main(["serve", "--host", "0.0.0.0", "--port", "9001"]) == 0
    assert len(uvicorn_runs) == 1
    _, kwargs = uvicorn_runs[0]
    assert kwargs.get("host") == "0.0.0.0"
    assert kwargs.get("port") == 9001


def test_serve_defaults(env, uvicorn_runs):
    assert main(["serve"]) == 0
    _, kwargs = uvicorn_runs[0]
    assert kwargs.get("host") == "127.0.0.1"
    assert kwargs.get("port") == 8000


# --------------------------------------------------------------------------------------
# additional cases
# --------------------------------------------------------------------------------------


def test_ask_llm_error_exits_non_zero(env, capsys):
    env.llm.error = LLMError("upstream is down")
    env.llm.data = None
    rc = main(["ask", "Can a customer make us delete their data?"])
    assert isinstance(rc, int)
    assert rc != 0


def test_ask_empty_question_exits_non_zero(env, capsys):
    rc = main(["ask", "   "])
    assert isinstance(rc, int)
    assert rc != 0
    assert env.llm.calls == []


def test_search_without_results_says_so(env, capsys):
    env.retriever.handler = lambda query, k, regulation, mode: []
    rc = main(["search", "zebra quokka"])
    assert isinstance(rc, int)
    out = capsys.readouterr().out
    assert re.search(r"\bno\b.*\b(results?|hits?|matches|matching)\b", out, re.I), out


def test_eval_answers_judge_builds_and_uses_a_judge_llm(env, fakes, monkeypatch, capsys):
    import anthropic

    judge = fakes.LLM(
        handler=lambda system, user, schema: {"verdict": "supported", "reason": "ok"},
        name="judge",
        model="judge-model",
    )
    built: list[object] = []

    def fake_make_llm(settings, timeout_s=None):
        built.append(settings)
        return judge

    monkeypatch.setattr(llm_mod, "make_llm", fake_make_llm)
    monkeypatch.setattr(cli, "make_llm", fake_make_llm, raising=False)
    monkeypatch.setattr(wiring, "make_llm", fake_make_llm, raising=False)

    # never reach a real model, whatever path the CLI takes
    def no_subprocess(*args, **kwargs):
        raise AssertionError("tests must not run the Claude Code CLI")

    def no_anthropic(*args, **kwargs):
        raise AssertionError("tests must not create a real Anthropic client")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(anthropic, "Anthropic", no_anthropic)

    cases = env.tmp / "answers.jsonl"
    cases.write_text(
        '{"id": "a1", "question": "Can they delete my data?", "expect_answerable": true, '
        '"expected": ["GDPR Art. 17"]}\n',
        encoding="utf-8",
    )
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    assert main(["eval", "answers", "--cases", str(cases), "--out", str(out_dir), "--judge"]) == 0

    assert built == [env.settings]
    assert len(judge.calls) == 1
    assert "Can they delete my data?" in judge.calls[0].user
    report = json.loads((out_dir / "answers.json").read_text(encoding="utf-8"))
    assert report["metrics"]["faithfulness"] == 1.0


def test_serve_passes_the_app_from_create_app_to_uvicorn(env, uvicorn_runs, monkeypatch):
    sentinel = object()
    calls: list[tuple[tuple, dict]] = []

    def fake_create_app(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(api, "create_app", fake_create_app)
    monkeypatch.setattr(cli, "create_app", fake_create_app, raising=False)

    assert main(["serve", "--port", "8123"]) == 0
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert all(a is None for a in args)
    assert kwargs.get("service_factory") is None
    run_args, run_kwargs = uvicorn_runs[0]
    app = run_args[0] if run_args else run_kwargs.get("app")
    assert app is sentinel
    assert run_kwargs.get("port") == 8123


# --------------------------------------------------------------------------------------
# §15.4: multi-query mode, --modes and the output stem
# --------------------------------------------------------------------------------------

ALL_FIVE_MODES = {"vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank"}


def _retrieval_cases(path):
    path.write_text(
        '{"id": "r1", "question": "Right to erasure?", "expected": ["GDPR Art. 17"], '
        '"regulation": "GDPR"}\n',
        encoding="utf-8",
    )
    return path


def test_search_multi_query_mode(env, capsys):
    assert main(["search", "fix my wrong address", "--mode", "multi_query_rerank"]) == 0
    assert env.retriever.calls[-1].mode == "multi_query_rerank"
    assert "GDPR Art. 17(1)" in capsys.readouterr().out


def test_eval_retrieval_defaults_to_all_five_modes(env, capsys):
    cases = _retrieval_cases(env.tmp / "retrieval.jsonl")
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    assert main(["eval", "retrieval", "--cases", str(cases), "--out", str(out_dir)]) == 0
    report = json.loads((out_dir / "retrieval.json").read_text(encoding="utf-8"))
    assert set(report["modes"]) == ALL_FIVE_MODES
    assert {c.mode for c in env.retriever.calls} == ALL_FIVE_MODES


def test_eval_retrieval_modes_option(env, capsys):
    cases = _retrieval_cases(env.tmp / "retrieval.jsonl")
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    argv = ["eval", "retrieval", "--cases", str(cases), "--out", str(out_dir)]
    assert main([*argv, "--modes", "vector,multi_query_rerank"]) == 0
    report = json.loads((out_dir / "retrieval.json").read_text(encoding="utf-8"))
    assert set(report["modes"]) == {"vector", "multi_query_rerank"}
    assert {c.mode for c in env.retriever.calls} == {"vector", "multi_query_rerank"}


@pytest.mark.parametrize("modes", ["vector,bogus", "semantic", "HYBRID"])
def test_eval_retrieval_rejects_unknown_modes(env, capsys, modes):
    cases = _retrieval_cases(env.tmp / "retrieval.jsonl")
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    argv = ["eval", "retrieval", "--cases", str(cases), "--out", str(out_dir), "--modes", modes]
    try:
        rc = main(argv)
    except SystemExit as exc:  # argparse-style validation is fine too
        rc = exc.code
    assert rc not in (0, None)
    assert env.retriever.calls == []
    assert not (out_dir / "retrieval.json").exists()


def test_eval_retrieval_output_stem_comes_from_the_cases_file(env, capsys):
    cases = _retrieval_cases(env.tmp / "retrieval_holdout.jsonl")
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    assert main(["eval", "retrieval", "--cases", str(cases), "--out", str(out_dir)]) == 0
    assert (out_dir / "retrieval_holdout.json").exists()
    assert (out_dir / "retrieval_holdout.md").exists()
    assert not (out_dir / "retrieval.json").exists()
    assert not (out_dir / "retrieval.md").exists()
    report = json.loads((out_dir / "retrieval_holdout.json").read_text(encoding="utf-8"))
    assert report["n"] == 1


# --------------------------------------------------------------------------------------
# round 2: duplicate --modes, eval answers output name, §17 serve fail-fast
# --------------------------------------------------------------------------------------


def test_eval_retrieval_duplicate_modes_run_once_in_order(env, capsys):
    cases = _retrieval_cases(env.tmp / "retrieval.jsonl")
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    argv = ["eval", "retrieval", "--cases", str(cases), "--out", str(out_dir)]
    assert main([*argv, "--modes", "keyword,vector,keyword,vector,keyword"]) == 0
    assert [c.mode for c in env.retriever.calls] == ["keyword", "vector"]
    report = json.loads((out_dir / "retrieval.json").read_text(encoding="utf-8"))
    assert list(report["modes"]) == ["keyword", "vector"]


def _answer_cases(path):
    path.write_text(
        '{"id": "a1", "question": "Can they delete my data?", "expect_answerable": true, '
        '"expected": ["GDPR Art. 17"]}\n',
        encoding="utf-8",
    )
    return path


def test_eval_answers_output_stem_comes_from_the_cases_file(env, capsys):
    cases = _answer_cases(env.tmp / "answers_holdout.jsonl")
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    assert main(["eval", "answers", "--cases", str(cases), "--out", str(out_dir)]) == 0
    assert (out_dir / "answers_holdout.json").exists()
    assert (out_dir / "answers_holdout.md").exists()
    assert not (out_dir / "answers.json").exists()
    report = json.loads((out_dir / "answers_holdout.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in report["cases"]] == ["a1"]


def test_eval_answers_default_cases_name_gives_answers_json(env, capsys):
    cases = _answer_cases(env.tmp / "answers.jsonl")
    out_dir = env.tmp / "results"
    out_dir.mkdir()
    assert main(["eval", "answers", "--cases", str(cases), "--out", str(out_dir)]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["answers.json", "answers.md"]


@pytest.mark.parametrize("mode", ["bogus", "HYBRID_RERANK", "multi_query"])
def test_serve_fails_fast_on_unknown_retrieval_mode(env, uvicorn_runs, monkeypatch, capsys, mode):
    bad = Settings(data_dir=env.tmp / "data", retrieval_mode=mode)
    monkeypatch.setattr(config.Settings, "from_env", classmethod(lambda cls, env=None: bad))
    assert main(["serve"]) == 2
    assert uvicorn_runs == []
    assert capsys.readouterr().err.strip()


def test_serve_accepts_multi_query_retrieval_mode(env, uvicorn_runs, monkeypatch):
    good = Settings(data_dir=env.tmp / "data", retrieval_mode="multi_query_rerank")
    monkeypatch.setattr(config.Settings, "from_env", classmethod(lambda cls, env=None: good))
    assert main(["serve"]) == 0
    assert len(uvicorn_runs) == 1
