"""Structured JSON generation with Claude: the Anthropic API or the local Claude Code CLI."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import anthropic

if TYPE_CHECKING:
    from compliance_qa.config import Settings

_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_OUTPUT_TAIL_CHARS = 500
_CLAUDE_CODE_TIMEOUT_S = 300.0

Runner = Callable[[list[str], str, float], "subprocess.CompletedProcess[str]"]


class LLMError(Exception):
    """The language model could not produce a usable answer."""


@dataclass(frozen=True)
class LLMResult:
    data: dict
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLM(Protocol):
    name: str

    def generate_json(self, system: str, user: str, schema: dict) -> LLMResult: ...


# --------------------------------------------------------------------------------------
# Anthropic API (production)
# --------------------------------------------------------------------------------------


class AnthropicLLM:
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        max_tokens: int = 16000,
        client: Any = None,
        timeout_s: float | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client
        self.timeout_s = timeout_s

    def generate_json(self, system: str, user: str, schema: dict) -> LLMResult:
        # A per-request timeout only when one is set; otherwise the SDK default applies.
        timeout = {} if self.timeout_s is None else {"timeout": self.timeout_s}
        try:
            response = self._get_client().beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": schema},
                },
                betas=[_FALLBACK_BETA],
                fallbacks="default",
                **timeout,
            )
        except anthropic.APIError as exc:  # includes APITimeoutError
            raise LLMError(f"Anthropic API error: {exc}") from exc

        _check_stop_reason(response)
        text = next((block.text for block in response.content if block.type == "text"), None)
        if text is None:
            raise LLMError("The model returned no text block")
        return LLMResult(
            data=_parse_json_object(text),
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client


def _check_stop_reason(response: Any) -> None:
    if response.stop_reason == "refusal":
        category = getattr(getattr(response, "stop_details", None), "category", None)
        detail = f" (category: {category})" if category else ""
        raise LLMError(f"The model declined to answer{detail}")
    if response.stop_reason == "max_tokens":
        raise LLMError("The model hit max_tokens before finishing the answer")


def _parse_json_object(text: str) -> dict:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"The model returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("The model returned JSON that is not an object")
    return data


# --------------------------------------------------------------------------------------
# Claude Code CLI (local development)
# --------------------------------------------------------------------------------------


def _run_subprocess(
    cmd: list[str], stdin: str, timeout_s: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, input=stdin, capture_output=True, text=True, timeout=timeout_s, check=False
    )


class ClaudeCodeLLM:
    """Runs `claude -p` headless with no tools, MCP servers, settings or saved session."""

    name = "claude-code"

    def __init__(
        self,
        model: str = "opus",
        binary: str = "claude",
        timeout_s: float = _CLAUDE_CODE_TIMEOUT_S,
        runner: Runner | None = None,
    ):
        self.model = model
        self.binary = binary
        self.timeout_s = timeout_s
        self._runner = runner or _run_subprocess

    def generate_json(self, system: str, user: str, schema: dict) -> LLMResult:
        payload = self._run(self._command(system, schema), user)
        if payload.get("is_error"):
            raise LLMError(f"Claude Code reported an error: {payload.get('result')}")
        data = payload.get("structured_output")
        if not isinstance(data, dict):
            raise LLMError("Claude Code returned no structured_output object")
        usage = payload.get("usage") or {}
        return LLMResult(
            data=data,
            model=next(iter(payload.get("modelUsage") or {}), self.model),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )

    def _command(self, system: str, schema: dict) -> list[str]:
        return [
            self.binary,
            "-p",
            "--system-prompt",
            system,
            "--json-schema",
            json.dumps(schema),
            "--output-format",
            "json",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--model",
            self.model,
        ]

    def _run(self, cmd: list[str], stdin: str) -> dict:
        try:
            completed = self._runner(cmd, stdin, self.timeout_s)
        except FileNotFoundError as exc:
            raise LLMError(
                f"Claude Code CLI not found ({self.binary!r}). Install Claude Code, "
                "or set LLM_BACKEND=anthropic and ANTHROPIC_API_KEY."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise LLMError(f"Claude Code timed out after {self.timeout_s:g} s") from exc
        except OSError as exc:  # e.g. CLAUDE_BIN points at a directory or a non-executable file
            raise LLMError(f"Could not run Claude Code ({self.binary!r}): {exc}") from exc
        if completed.returncode != 0:
            # Claude Code reports API failures as JSON on stdout, other failures on stderr.
            output = completed.stderr if (completed.stderr or "").strip() else completed.stdout
            tail = (output or "")[-_OUTPUT_TAIL_CHARS:]
            raise LLMError(f"Claude Code exited with code {completed.returncode}: {tail}")
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise LLMError("Claude Code printed output that is not JSON") from exc
        if not isinstance(payload, dict):
            raise LLMError("Claude Code printed JSON that is not an object")
        return payload


# --------------------------------------------------------------------------------------
# factory
# --------------------------------------------------------------------------------------


def make_llm(settings: Settings, timeout_s: float | None = None) -> LLM:
    """The configured backend. `timeout_s` caps each call; None keeps the backend's default."""
    backend = settings.llm_backend
    if backend == "auto":
        backend = "anthropic" if settings.anthropic_api_key else "claude-code"
    if backend == "anthropic":
        # Without a key in settings, the SDK reads ANTHROPIC_API_KEY itself when first used.
        key = settings.anthropic_api_key
        client = anthropic.Anthropic(api_key=key) if key else None
        return AnthropicLLM(
            model=settings.anthropic_model,
            effort=settings.anthropic_effort,
            client=client,
            timeout_s=timeout_s,
        )
    if backend == "claude-code":
        return ClaudeCodeLLM(
            model=settings.claude_code_model,
            binary=settings.claude_bin,
            timeout_s=_CLAUDE_CODE_TIMEOUT_S if timeout_s is None else timeout_s,
        )
    raise ValueError(
        f"Unknown LLM_BACKEND {settings.llm_backend!r}; use auto, anthropic or claude-code"
    )
