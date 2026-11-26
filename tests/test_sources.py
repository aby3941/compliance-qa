"""§2 sources.py: registry, URLs, raw_path and download (Cellar API, no network)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from compliance_qa.sources import (
    SOURCES,
    Source,
    cellar_url,
    download,
    eurlex_url,
    get_source,
    raw_path,
)

from compliance_qa import sources

VALID_BODY = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    b'<div class="eli-subdivision" id="art_1"><p class="oj-normal">Text.</p></div>'
    b"</body></html>"
)


def mock_client(handler) -> httpx.Client:
    # trust_env=False so proxy env vars can never route the request away from the mock.
    return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)


# --------------------------------------------------------------------------------------
# Registry and URLs
# --------------------------------------------------------------------------------------


def test_sources_are_exactly_gdpr_then_ai_act():
    assert SOURCES == (
        Source(
            key="GDPR", short="GDPR", name="General Data Protection Regulation", celex="32016R0679"
        ),
        Source(
            key="AI_ACT", short="AI Act", name="Artificial Intelligence Act", celex="32024R1689"
        ),
    )
    assert isinstance(SOURCES, tuple)


def test_source_is_frozen():
    with pytest.raises(AttributeError):
        SOURCES[0].key = "X"  # type: ignore[misc]


def test_get_source_returns_registry_entries():
    assert get_source("GDPR") == SOURCES[0]
    assert get_source("AI_ACT") == SOURCES[1]
    assert get_source("AI_ACT").short == "AI Act"


@pytest.mark.parametrize("key", ["CCPA", "", "AI Act"])
def test_get_source_unknown_key_raises_key_error(key):
    with pytest.raises(KeyError):
        get_source(key)


def test_cellar_url():
    assert cellar_url("32016R0679") == "https://publications.europa.eu/resource/celex/32016R0679"


def test_eurlex_url():
    assert (
        eurlex_url("32024R1689", "anx_III")
        == "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689#anx_III"
    )
    assert (
        eurlex_url("32016R0679", "art_17")
        == "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679#art_17"
    )


def test_raw_path():
    assert raw_path(Path("data"), get_source("GDPR")) == Path("data") / "raw" / "32016R0679.xhtml"
    assert raw_path(Path("/x/y"), get_source("AI_ACT")) == Path("/x/y/raw/32024R1689.xhtml")


# --------------------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------------------


def test_download_fetches_from_cellar_with_headers_and_writes_bytes(tmp_path):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=VALID_BODY)

    data_dir = tmp_path / "does" / "not" / "exist"
    src = get_source("GDPR")
    with mock_client(handler) as client:
        path = download(src, data_dir, client=client)

    assert path == data_dir / "raw" / "32016R0679.xhtml"
    assert path.read_bytes() == VALID_BODY
    assert len(seen) == 1
    req = seen[0]
    assert req.method == "GET"
    assert str(req.url) == "https://publications.europa.eu/resource/celex/32016R0679"
    assert req.headers["accept"] == "application/xhtml+xml"
    assert req.headers["accept-language"] == "eng"
    # never spoof a browser
    assert "mozilla" not in req.headers.get("user-agent", "").lower()


def test_download_uses_a_120_second_timeout(tmp_path):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=VALID_BODY)

    with mock_client(handler) as client:
        download(get_source("AI_ACT"), tmp_path, client=client)

    timeout = seen[0].extensions["timeout"]
    assert timeout["read"] == pytest.approx(120)


def test_download_follows_redirects_with_injected_client(tmp_path):
    target = "https://publications.europa.eu/resource/cellar/abc-123.0006.03/DOC_1"
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == cellar_url("32024R1689"):
            return httpx.Response(303, headers={"Location": target})
        return httpx.Response(200, content=VALID_BODY)

    with mock_client(handler) as client:
        path = download(get_source("AI_ACT"), tmp_path, client=client)

    assert seen == [cellar_url("32024R1689"), target]
    assert path == tmp_path / "raw" / "32024R1689.xhtml"
    assert path.read_bytes() == VALID_BODY


def test_download_skips_existing_file_without_request(tmp_path):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=VALID_BODY)

    src = get_source("GDPR")
    existing = raw_path(tmp_path, src)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"old content")

    with mock_client(handler) as client:
        path = download(src, tmp_path, client=client)

    assert path == existing
    assert calls == []
    assert existing.read_bytes() == b"old content"


def test_download_force_overwrites_existing_file(tmp_path):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=VALID_BODY)

    src = get_source("GDPR")
    existing = raw_path(tmp_path, src)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"old content")

    with mock_client(handler) as client:
        path = download(src, tmp_path, force=True, client=client)

    assert path == existing
    assert len(calls) == 1
    assert existing.read_bytes() == VALID_BODY


@pytest.mark.parametrize("status", [404, 406, 500, 503])
def test_download_non_2xx_raises_runtime_error_and_writes_nothing(tmp_path, status):
    def handler(request: httpx.Request) -> httpx.Response:
        # body even contains the marker, so only the status can be the reason
        return httpx.Response(status, content=VALID_BODY)

    src = get_source("AI_ACT")
    with mock_client(handler) as client, pytest.raises(RuntimeError, match="32024R1689"):
        download(src, tmp_path, client=client)

    assert not raw_path(tmp_path, src).exists()


def test_download_body_without_eli_subdivision_raises_and_writes_nothing(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"<html><body><p>Please enable JavaScript to view this page.</p></body></html>",
        )

    src = get_source("GDPR")
    with mock_client(handler) as client, pytest.raises(RuntimeError, match="32016R0679"):
        download(src, tmp_path, client=client)

    assert not raw_path(tmp_path, src).exists()


def test_download_failure_with_force_keeps_existing_file_intact(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"server error")

    src = get_source("GDPR")
    existing = raw_path(tmp_path, src)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"previous good copy")

    with mock_client(handler) as client, pytest.raises(RuntimeError, match="32016R0679"):
        download(src, tmp_path, force=True, client=client)

    assert existing.read_bytes() == b"previous good copy"


def test_download_without_client_creates_and_closes_its_own(tmp_path, monkeypatch):
    created: list[httpx.Client] = []
    seen: list[httpx.Request] = []
    real_client_cls = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=VALID_BODY)

    class RecordingClient(real_client_cls):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            kwargs["trust_env"] = False
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(httpx, "Client", RecordingClient)
    monkeypatch.setattr(sources, "Client", RecordingClient, raising=False)

    path = download(get_source("AI_ACT"), tmp_path)

    assert path.read_bytes() == VALID_BODY
    assert len(created) == 1
    assert created[0].is_closed
    assert len(seen) == 1
    assert seen[0].headers["accept"] == "application/xhtml+xml"
