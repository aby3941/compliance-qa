"""The two regulations, their official URLs and download from the EU Publications Office."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

logger = logging.getLogger(__name__)

RegulationKey = Literal["GDPR", "AI_ACT"]

_DOWNLOAD_HEADERS = {"Accept": "application/xhtml+xml", "Accept-Language": "eng"}
_DOWNLOAD_TIMEOUT_S = 120.0
_EXPECTED_MARKER = b"eli-subdivision"


@dataclass(frozen=True)
class Source:
    key: str
    short: str
    name: str
    celex: str


SOURCES: tuple[Source, ...] = (
    Source(key="GDPR", short="GDPR", name="General Data Protection Regulation", celex="32016R0679"),
    Source(key="AI_ACT", short="AI Act", name="Artificial Intelligence Act", celex="32024R1689"),
)


def get_source(key: str) -> Source:
    for source in SOURCES:
        if source.key == key:
            return source
    raise KeyError(key)


def cellar_url(celex: str) -> str:
    return f"https://publications.europa.eu/resource/celex/{celex}"


def eurlex_url(celex: str, anchor: str) -> str:
    return f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}#{anchor}"


def raw_path(data_dir: Path, source: Source) -> Path:
    return data_dir / "raw" / f"{source.celex}.xhtml"


def download(
    source: Source, data_dir: Path, *, force: bool = False, client: httpx.Client | None = None
) -> Path:
    """Fetch the official XHTML from the Cellar API into `raw_path` (skipped if already there)."""
    path = raw_path(data_dir, source)
    if path.exists() and not force:
        return path
    if client is None:
        with httpx.Client() as own_client:
            body = _fetch(own_client, source.celex)
    else:
        body = _fetch(client, source.celex)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(body)
    partial.replace(path)  # atomic: a crash never leaves a truncated file behind
    logger.info("downloaded %s (%d bytes) to %s", source.celex, len(body), path)
    return path


def _fetch(client: httpx.Client, celex: str) -> bytes:
    response = client.get(
        cellar_url(celex),
        headers=_DOWNLOAD_HEADERS,
        follow_redirects=True,
        timeout=_DOWNLOAD_TIMEOUT_S,
    )
    if not response.is_success:
        raise RuntimeError(f"Download of CELEX {celex} failed with HTTP {response.status_code}")
    if _EXPECTED_MARKER not in response.content:
        raise RuntimeError(f"Download of CELEX {celex} did not return the expected XHTML document")
    return response.content
