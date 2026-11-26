"""§8 llm.py: AnthropicLLM (fake client), ClaudeCodeLLM (fake runner), make_llm."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from compliance_qa import llm as llm_mod
from compliance_qa.config import Settings
from compliance_qa.llm import AnthropicLLM, ClaudeCodeLLM, LLMError, LLMResult, make_llm

SYSTEM = "You answer questions about two EU regulations."
USER = "<sources>\n</sources>\n\nQuestion: Can they delete my data?"
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answerable"],
    "properties": {"answerable": {"type": "boolean"}},
}


# --------------------------------------------------------------------------------------
# LLMResult / LLMError
# --------------------------------------------------------------------------------------


def test_llm_result_defaults_and_frozen():
    r = LLMResult(data={"a": 1}, model="m")
    assert r.input_tokens is None and r.output_tokens is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.model = "x"  # type: ignore[misc]


def test_llm_error_is_an_exception():
    assert issubclass(LLMError, Exception)


# --------------------------------------------------------------------------------------
# AnthropicLLM
# --------------------------------------------------------------------------------------


def test_anthropic_name():
    assert AnthropicLLM.name == "anthropic"
    assert AnthropicLLM(client=object()).name == "anthropic"


def test_anthropic_sends_exactly_the_specified_request(fakes):
    client = fakes.AnthropicClient(response=fakes.anthropic_response())
    AnthropicLLM(client=client).generate_json(SYSTEM, USER, SCHEMA)

    assert len(client.calls) == 1
    assert client.calls[0] == {
        "model": "claude-opus-5-5",
        "max_tokens": 16000,
        "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": USER}],
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
    }


def test_anthropic_never_sends_sampling_or_thinking_params(fakes):
    client = fakes.AnthropicClient(response=fakes.anthropic_response())
    AnthropicLLM(
        model="claude-sonnet-5", effort="high", max_tokens=4000, client=client
    ).generate_json(SYSTEM, USER, SCHEMA)
    kwargs = client.calls[0]
    for forbidden in ("temperature", "top_p", "top_k", "thinking"):
        assert forbidden not in kwargs
    assert kwargs["model"] == "claude-sonnet-5"
    assert kwargs["max_tokens"] == 4000
    assert kwargs["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": SCHEMA},
    }


def test_anthropic_parses_first_text_block_and_reports_model_and_tokens(fakes):
    response = fakes.anthropic_response(
        content=[
            SimpleNamespace(type="thinking", thinking="...", signature="s"),
            SimpleNamespace(type="text", text='{"answerable": true, "n": 1}'),
            SimpleNamespace(type="text", text='{"answerable": false, "n": 2}'),
        ],
        model="claude-opus-5-5-20261101",
        input_tokens=321,
        output_tokens=45,
    )
    result = AnthropicLLM(client=fakes.AnthropicClient(response=response)).generate_json(
        SYSTEM, USER, SCHEMA
    )
    assert isinstance(result, LLMResult)
    assert result.data == {"answerable": True, "n": 1}
    assert result.model == "claude-opus-5-5-20261101"
    assert result.input_tokens == 321
    assert result.output_tokens == 45


def test_anthropic_refusal_raises_with_category(fakes):
    response = fakes.anthropic_response(
        stop_reason="refusal", stop_details=SimpleNamespace(category="cyber", explanation=None)
    )
    with pytest.raises(LLMError, match="cyber"):
        AnthropicLLM(client=fakes.AnthropicClient(response=response)).generate_json(
            SYSTEM, USER, SCHEMA
        )


def test_anthropic_refusal_without_details_raises(fakes):
    response = fakes.anthropic_response(stop_reason="refusal", stop_details=None)
    with pytest.raises(LLMError):
        AnthropicLLM(client=fakes.AnthropicClient(response=response)).generate_json(
            SYSTEM, USER, SCHEMA
        )


def test_anthropic_max_tokens_raises(fakes):
    response = fakes.anthropic_response(text='{"answerable": tr', stop_reason="max_tokens")
    with pytest.raises(LLMError):
        AnthropicLLM(client=fakes.AnthropicClient(response=response)).generate_json(
            SYSTEM, USER, SCHEMA
        )


def test_anthropic_without_text_block_raises(fakes):
    response = fakes.anthropic_response(text=None)
    with pytest.raises(LLMError):
        AnthropicLLM(client=fakes.AnthropicClient(response=response)).generate_json(
            SYSTEM, USER, SCHEMA
        )


def test_anthropic_empty_content_raises(fakes):
    response = fakes.anthropic_response(content=[])
    with pytest.raises(LLMError):
        AnthropicLLM(client=fakes.AnthropicClient(response=response)).generate_json(
            SYSTEM, USER, SCHEMA
        )


@pytest.mark.parametrize("text", ["not json", "", '{"answerable": '])
def test_anthropic_invalid_json_raises(fakes, text):
    response = fakes.anthropic_response(text=text)
    with pytest.raises(LLMError):
        AnthropicLLM(client=fakes.AnthropicClient(response=response)).generate_json(
            SYSTEM, USER, SCHEMA
        )


def _api_errors():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return [
        anthropic.APIConnectionError(request=request),
        anthropic.InternalServerError(
            "overloaded", response=httpx.Response(529, request=request), body=None
        ),
        anthropic.BadRequestError(
            "temperature is not supported", response=httpx.Response(400, request=request), body=None
        ),
        anthropic.APIError("generic failure", request, body=None),
    ]


@pytest.mark.parametrize("error", _api_errors(), ids=lambda e: type(e).__name__)
def test_anthropic_api_errors_become_chained_llm_errors(fakes, error):
    client = fakes.AnthropicClient(error=error)
    with pytest.raises(LLMError) as info:
        AnthropicLLM(client=client).generate_json(SYSTEM, USER, SCHEMA)
    assert info.value.__cause__ is error


def test_anthropic_default_client_is_created_lazily(fakes, monkeypatch):
    created: list[dict] = []
    client = fakes.AnthropicClient(response=fakes.anthropic_response())

    def factory(*args, **kwargs):
        created.append(kwargs)
        return client

    monkeypatch.setattr(anthropic, "Anthropic", factory)
    monkeypatch.setattr(llm_mod, "Anthropic", factory, raising=False)

    llm = AnthropicLLM()
    assert created == []
    llm.generate_json(SYSTEM, USER, SCHEMA)
    llm.generate_json(SYSTEM, USER, SCHEMA)
    assert len(created) == 1
    assert len(client.calls) == 2


# --------------------------------------------------------------------------------------
# ClaudeCodeLLM
# --------------------------------------------------------------------------------------


def cc_payload(**overrides) -> str:
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "",
        "structured_output": {"answerable": True, "answer": "Yes [1].", "citations": []},
        "usage": {"input_tokens": 1500, "output_tokens": 120},
        "modelUsage": {
            "claude-opus-5-5-20261101": {"inputTokens": 1500, "outputTokens": 120},
            "claude-haiku-4-5-20251001": {"inputTokens": 10, "outputTokens": 1},
        },
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_claude_code_name():
    assert ClaudeCodeLLM.name == "claude-code"


def test_claude_code_exact_command_and_stdin(fakes):
    runner = fakes.Runner(stdout=cc_payload())
    llm = ClaudeCodeLLM(model="sonnet", binary="/opt/bin/claude", timeout_s=42.5, runner=runner)
    llm.generate_json(SYSTEM, USER, SCHEMA)

    assert len(runner.calls) == 1
    call = runner.calls[0]
    assert call.cmd == [
        "/opt/bin/claude",
        "-p",
        "--system-prompt",
        SYSTEM,
        "--json-schema",
        json.dumps(SCHEMA),
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--model",
        "sonnet",
    ]
    assert call.stdin == USER
    assert USER not in call.cmd
    assert call.timeout_s == 42.5


def test_claude_code_defaults(fakes):
    runner = fakes.Runner(stdout=cc_payload())
    ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    call = runner.calls[0]
    assert call.cmd[0] == "claude"
    assert call.cmd[-2:] == ["--model", "opus"]
    assert call.timeout_s == 300.0


def test_claude_code_result_fields(fakes):
    runner = fakes.Runner(stdout=cc_payload())
    result = ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    assert isinstance(result, LLMResult)
    assert result.data == {"answerable": True, "answer": "Yes [1].", "citations": []}
    assert result.model == "claude-opus-5-5-20261101"
    assert result.input_tokens == 1500
    assert result.output_tokens == 120


@pytest.mark.parametrize("model_usage", [None, {}])
def test_claude_code_model_falls_back_to_argument(fakes, model_usage):
    raw = json.loads(cc_payload())
    if model_usage is None:
        del raw["modelUsage"]
    else:
        raw["modelUsage"] = model_usage
    runner = fakes.Runner(stdout=json.dumps(raw))
    result = ClaudeCodeLLM(model="sonnet", runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    assert result.model == "sonnet"


def test_claude_code_tokens_absent_are_none(fakes):
    raw = json.loads(cc_payload())
    del raw["usage"]
    runner = fakes.Runner(stdout=json.dumps(raw))
    result = ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.data["answerable"] is True


def test_claude_code_binary_not_found(fakes):
    runner = fakes.Runner(error=FileNotFoundError(2, "No such file or directory", "claude"))
    with pytest.raises(LLMError) as info:
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    message = str(info.value)
    assert "Claude Code" in message
    assert "LLM_BACKEND=anthropic" in message


def test_claude_code_timeout(fakes):
    runner = fakes.Runner(error=subprocess.TimeoutExpired(cmd=["claude"], timeout=300))
    with pytest.raises(LLMError):
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)


def test_claude_code_nonzero_exit_includes_stderr_tail(fakes):
    stderr = "HEAD_MARKER " + "x" * 1000 + " TAIL_MARKER: rate limited"
    runner = fakes.Runner(stdout="", returncode=1, stderr=stderr)
    with pytest.raises(LLMError) as info:
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    message = str(info.value)
    assert stderr[-500:] in message
    assert "HEAD_MARKER" not in message


@pytest.mark.parametrize("stdout", ["", "not json", "Error: something\n", "{"])
def test_claude_code_non_json_stdout(fakes, stdout):
    runner = fakes.Runner(stdout=stdout)
    with pytest.raises(LLMError):
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)


def test_claude_code_is_error_includes_result(fakes):
    runner = fakes.Runner(stdout=cc_payload(is_error=True, result="Credit balance is too low"))
    with pytest.raises(LLMError, match="Credit balance is too low"):
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)


@pytest.mark.parametrize("structured", ["missing", None, "a string", ["a", "list"], 42])
def test_claude_code_missing_or_non_dict_structured_output(fakes, structured):
    raw = json.loads(cc_payload())
    if structured == "missing":
        del raw["structured_output"]
    else:
        raw["structured_output"] = structured
    runner = fakes.Runner(stdout=json.dumps(raw))
    with pytest.raises(LLMError):
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)


def test_claude_code_default_runner_uses_subprocess_run(monkeypatch):
    seen: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        seen.append((list(cmd), kwargs))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=cc_payload(), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = ClaudeCodeLLM(timeout_s=12.0).generate_json(SYSTEM, USER, SCHEMA)

    assert result.data["answerable"] is True
    assert len(seen) == 1
    cmd, kwargs = seen[0]
    assert cmd[0] == "claude"
    assert kwargs == {
        "input": USER,
        "capture_output": True,
        "text": True,
        "timeout": 12.0,
        "check": False,
    }


def test_claude_code_default_runner_missing_binary_is_llm_error(tmp_path):
    missing = str(tmp_path / "no-such-claude-binary")
    with pytest.raises(LLMError, match="LLM_BACKEND=anthropic"):
        ClaudeCodeLLM(binary=missing, timeout_s=5).generate_json(SYSTEM, USER, SCHEMA)


# --------------------------------------------------------------------------------------
# make_llm
# --------------------------------------------------------------------------------------


@pytest.fixture
def patched_anthropic(fakes, monkeypatch):
    client = fakes.AnthropicClient(response=fakes.anthropic_response())
    created: list[dict] = []

    def factory(*args, **kwargs):
        created.append(kwargs)
        return client

    monkeypatch.setattr(anthropic, "Anthropic", factory)
    monkeypatch.setattr(llm_mod, "Anthropic", factory, raising=False)
    return SimpleNamespace(client=client, created=created)


def test_make_llm_auto_with_key_is_anthropic_with_settings(patched_anthropic):
    s = Settings(
        llm_backend="auto",
        anthropic_api_key="sk-test",
        anthropic_model="claude-sonnet-5",
        anthropic_effort="high",
    )
    llm = make_llm(s)
    assert isinstance(llm, AnthropicLLM)
    assert llm.name == "anthropic"
    llm.generate_json(SYSTEM, USER, SCHEMA)
    kwargs = patched_anthropic.client.calls[0]
    assert kwargs["model"] == "claude-sonnet-5"
    assert kwargs["output_config"]["effort"] == "high"


def test_make_llm_auto_without_key_is_claude_code_with_settings(monkeypatch):
    seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=cc_payload(), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    s = Settings(
        llm_backend="auto",
        anthropic_api_key=None,
        claude_code_model="sonnet",
        claude_bin="/x/claude",
    )
    llm = make_llm(s)
    assert isinstance(llm, ClaudeCodeLLM)
    assert llm.name == "claude-code"
    llm.generate_json(SYSTEM, USER, SCHEMA)
    assert seen[0][0] == "/x/claude"
    assert seen[0][-2:] == ["--model", "sonnet"]


def test_make_llm_explicit_backends(patched_anthropic):
    assert isinstance(
        make_llm(Settings(llm_backend="anthropic", anthropic_api_key=None)), AnthropicLLM
    )
    assert isinstance(
        make_llm(Settings(llm_backend="claude-code", anthropic_api_key="sk-test")), ClaudeCodeLLM
    )


@pytest.mark.parametrize("backend", ["openai", "", "claude", "Anthropic "])
def test_make_llm_invalid_backend_raises(backend):
    with pytest.raises(ValueError):
        make_llm(Settings(llm_backend=backend))


# --------------------------------------------------------------------------------------
# additional error paths
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(13, "Permission denied", "claude"),
        IsADirectoryError(21, "Is a directory", "claude"),
        OSError(8, "Exec format error", "claude"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_claude_code_any_os_error_from_the_runner_is_llm_error(fakes, error):
    runner = fakes.Runner(error=error)
    with pytest.raises(LLMError):
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)


def test_claude_code_default_runner_binary_is_a_directory(tmp_path):
    with pytest.raises(LLMError):
        ClaudeCodeLLM(binary=str(tmp_path), timeout_s=5).generate_json(SYSTEM, USER, SCHEMA)


def test_claude_code_default_runner_binary_not_executable(tmp_path):
    binary = tmp_path / "claude"
    binary.write_text("not a program\n", encoding="utf-8")
    binary.chmod(0o644)
    with pytest.raises(LLMError):
        ClaudeCodeLLM(binary=str(binary), timeout_s=5).generate_json(SYSTEM, USER, SCHEMA)


def test_claude_code_nonzero_exit_with_empty_stderr_still_explains(fakes):
    runner = fakes.Runner(stdout="", returncode=17, stderr="")
    with pytest.raises(LLMError) as info:
        ClaudeCodeLLM(runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    assert "17" in str(info.value)


@pytest.mark.parametrize("backend", ["auto", "anthropic"])
def test_make_llm_passes_settings_api_key_to_the_client(patched_anthropic, monkeypatch, backend):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = make_llm(Settings(llm_backend=backend, anthropic_api_key="sk-ant-from-settings"))
    llm.generate_json(SYSTEM, USER, SCHEMA)
    assert len(patched_anthropic.created) == 1
    assert patched_anthropic.created[0].get("api_key") == "sk-ant-from-settings"
    assert len(patched_anthropic.client.calls) == 1


# --------------------------------------------------------------------------------------
# §17: request timeouts
# --------------------------------------------------------------------------------------

SPEC_KWARGS = {
    "model": "claude-opus-5-5",
    "max_tokens": 16000,
    "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": USER}],
    "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    "betas": ["server-side-fallback-2026-07-01"],
    "fallbacks": "default",
}


def test_anthropic_timeout_is_sent_per_request_when_set(fakes):
    client = fakes.AnthropicClient(response=fakes.anthropic_response())
    AnthropicLLM(client=client, timeout_s=12.5).generate_json(SYSTEM, USER, SCHEMA)
    assert client.calls == [{**SPEC_KWARGS, "timeout": 12.5}]


def test_anthropic_without_timeout_sends_no_timeout_keyword(fakes):
    client = fakes.AnthropicClient(response=fakes.anthropic_response())
    AnthropicLLM(client=client, timeout_s=None).generate_json(SYSTEM, USER, SCHEMA)
    assert client.calls == [SPEC_KWARGS]
    assert "timeout" not in client.calls[0]


def test_anthropic_timeout_is_the_last_positional_argument(fakes):
    client = fakes.AnthropicClient(response=fakes.anthropic_response())
    AnthropicLLM("claude-sonnet-5", "low", 4000, client, 7.0).generate_json(SYSTEM, USER, SCHEMA)
    kwargs = client.calls[0]
    assert (kwargs["model"], kwargs["max_tokens"], kwargs["timeout"]) == (
        "claude-sonnet-5",
        4000,
        7.0,
    )
    assert kwargs["output_config"]["effort"] == "low"


def _recording_run(seen):
    def fake_run(cmd, **kwargs):
        seen.append(kwargs)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=cc_payload(), stderr="")

    return fake_run


def test_make_llm_timeout_reaches_claude_code(monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(subprocess, "run", _recording_run(seen))
    make_llm(Settings(llm_backend="claude-code"), timeout_s=4.5).generate_json(SYSTEM, USER, SCHEMA)
    make_llm(Settings(llm_backend="claude-code")).generate_json(SYSTEM, USER, SCHEMA)
    assert [kwargs["timeout"] for kwargs in seen] == [4.5, 300.0]


def test_make_llm_timeout_reaches_anthropic(patched_anthropic, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = Settings(llm_backend="anthropic", anthropic_api_key="sk-test")
    make_llm(settings, timeout_s=9.0).generate_json(SYSTEM, USER, SCHEMA)
    make_llm(settings).generate_json(SYSTEM, USER, SCHEMA)
    with_timeout, without_timeout = patched_anthropic.client.calls
    assert with_timeout["timeout"] == 9.0
    assert "timeout" not in without_timeout


def test_make_llm_timeout_keyword_is_optional_for_auto(monkeypatch):
    seen: list[dict] = []
    monkeypatch.setattr(subprocess, "run", _recording_run(seen))
    llm = make_llm(Settings(llm_backend="auto", anthropic_api_key=None), timeout_s=2.0)
    assert isinstance(llm, ClaudeCodeLLM)
    llm.generate_json(SYSTEM, USER, SCHEMA)
    assert seen[0]["timeout"] == 2.0


def test_claude_code_timeout_is_an_llm_error(fakes):
    runner = fakes.Runner(error=subprocess.TimeoutExpired(cmd=["claude"], timeout=2.0))
    with pytest.raises(LLMError):
        ClaudeCodeLLM(timeout_s=2.0, runner=runner).generate_json(SYSTEM, USER, SCHEMA)
    assert runner.calls[0].timeout_s == 2.0
