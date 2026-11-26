"""Turn the official Cellar/EUR-Lex XHTML of a regulation into citable chunks (SPEC §3)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from lxml import etree

from compliance_qa.models import Chunk
from compliance_qa.sources import Source, eurlex_url

MAX_CHARS: int = 1800
LEAD_IN_CHARS: int = 300

_RECITAL_ID = re.compile(r"^rct_(\d+)$")
_ARTICLE_ID = re.compile(r"^art_(\d+)$")
_ANNEX_ID = re.compile(r"^anx_([IVXLC]+)$")
_PARAGRAPH_ID = re.compile(r"^\d{3}\.(\d{3})$")

_WHITESPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([;,.:])")

# Elements that separate words visually, so their boundaries become a space.
_BLOCK_TAGS = frozenset({"p", "div", "table", "tbody", "thead", "tr", "td", "th", "li", "br"})
_ARTICLE_HEADING_CLASSES = frozenset({"oj-ti-art", "oj-sti-art", "eli-title"})


@dataclass(frozen=True)
class _Unit:
    """A citable unit before splitting: one recital, article paragraph or annex."""

    id: str
    kind: str
    ref: str
    title: str
    anchor: str
    blocks: list[str]


def parse_regulation(xhtml: str | bytes, source: Source) -> list[Chunk]:
    """Parse a regulation into chunks, in document order."""
    root = _parse_xml(xhtml)
    _remove_footnote_references(root)
    chunks: list[Chunk] = []
    for unit in _units(root, source):
        chunks.extend(_chunks(unit, source))
    return chunks


# --------------------------------------------------------------------------------------
# XML helpers
# --------------------------------------------------------------------------------------


def _parse_xml(xhtml: str | bytes) -> etree._Element:
    data = xhtml.encode("utf-8") if isinstance(xhtml, str) else xhtml
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        huge_tree=True,
        remove_comments=True,
        remove_pis=True,
    )
    return etree.fromstring(data, parser)


def _elements(parent: etree._Element) -> Iterator[etree._Element]:
    """Direct child elements (no comments, entities or processing instructions)."""
    return (child for child in parent if isinstance(child.tag, str))


def _local_name(element: etree._Element) -> str:
    return etree.QName(element).localname


def _classes(element: etree._Element) -> set[str]:
    return set((element.get("class") or "").split())


def _remove_footnote_references(root: etree._Element) -> None:
    """Drop footnote markers such as `<a href="#ntr19-…">(<span>19</span>)</a>`, keeping tails."""
    markers = [
        a
        for a in root.iter()
        if isinstance(a.tag, str)
        and _local_name(a) == "a"
        and (a.get("href") or "").startswith("#ntr")
    ]
    for marker in markers:
        _remove_keeping_tail(marker)


def _remove_keeping_tail(element: etree._Element) -> None:
    parent = element.getparent()
    if element.tail:
        previous = element.getprevious()
        if previous is not None:
            previous.tail = (previous.tail or "") + element.tail
        else:
            parent.text = (parent.text or "") + element.tail
    parent.remove(element)


# --------------------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------------------


def _normalise(text: str) -> str:
    text = _WHITESPACE.sub(" ", text)
    return _SPACE_BEFORE_PUNCTUATION.sub(r"\1", text).strip()


def _raw_text(element: etree._Element, out: list[str]) -> None:
    if element.text:
        out.append(element.text)
    for child in element:
        if isinstance(child.tag, str):
            is_block = _local_name(child) in _BLOCK_TAGS
            if is_block:
                out.append(" ")
            _raw_text(child, out)
            if is_block:
                out.append(" ")
        if child.tail:
            out.append(child.tail)


def _block_text(element: etree._Element) -> str:
    parts: list[str] = []
    _raw_text(element, parts)
    return _normalise("".join(parts))


def _blocks(elements: Iterable[etree._Element]) -> list[str]:
    return [text for text in map(_block_text, elements) if text]


# --------------------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------------------


def _units(root: etree._Element, source: Source) -> Iterator[_Unit]:
    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        element_id = element.get("id") or ""
        if match := _RECITAL_ID.match(element_id):
            yield _recital(element, int(match.group(1)), source)
        elif match := _ARTICLE_ID.match(element_id):
            yield from _article(element, int(match.group(1)), source)
        elif match := _ANNEX_ID.match(element_id):
            yield _annex(element, match.group(1), source)


def _recital(element: etree._Element, n: int, source: Source) -> _Unit:
    # The whole recital is one block, so it is never split.
    text = re.sub(rf"^\({n}\)\s*", "", _block_text(element))
    return _Unit(
        id=f"{source.key}:rct_{n}",
        kind="recital",
        ref=f"{source.short} Recital {n}",
        title="",
        anchor=f"rct_{n}",
        blocks=[text] if text else [],
    )


def _article(element: etree._Element, n: int, source: Source) -> Iterator[_Unit]:
    title_element = next(
        (p for p in element.iter() if isinstance(p.tag, str) and "oj-sti-art" in _classes(p)),
        None,
    )
    title = _block_text(title_element) if title_element is not None else ""
    anchor = f"art_{n}"

    unnumbered: list[etree._Element] = []
    paragraphs: list[tuple[int, etree._Element]] = []
    for child in _elements(element):
        if _classes(child) & _ARTICLE_HEADING_CLASSES:
            continue
        match = _PARAGRAPH_ID.match(child.get("id") or "")
        if match and _local_name(child) == "div":
            paragraphs.append((int(match.group(1)), child))
        else:
            unnumbered.append(child)

    blocks = _blocks(unnumbered)
    if blocks:
        yield _Unit(
            id=f"{source.key}:{anchor}",
            kind="article",
            ref=f"{source.short} Art. {n}",
            title=title,
            anchor=anchor,
            blocks=blocks,
        )
    for m, paragraph in paragraphs:
        yield _Unit(
            id=f"{source.key}:{anchor}:p{m}",
            kind="article",
            ref=f"{source.short} Art. {n}({m})",
            title=title,
            anchor=anchor,
            blocks=_blocks(_elements(paragraph)),
        )


def _annex(element: etree._Element, roman: str, source: Source) -> _Unit:
    headings = [c for c in _elements(element) if "oj-doc-ti" in _classes(c)]
    body = [c for c in _elements(element) if "oj-doc-ti" not in _classes(c)]
    return _Unit(
        id=f"{source.key}:anx_{roman}",
        kind="annex",
        ref=f"{source.short} Annex {roman}",
        title=_block_text(headings[1]) if len(headings) > 1 else "",
        anchor=f"anx_{roman}",
        blocks=_blocks(body),
    )


# --------------------------------------------------------------------------------------
# splitting
# --------------------------------------------------------------------------------------


def _chunks(unit: _Unit, source: Source) -> list[Chunk]:
    if not unit.blocks:
        return []
    parts = _split(unit.blocks)
    url = eurlex_url(source.celex, unit.anchor)
    return [
        Chunk(
            id=f"{unit.id}:part{i}" if len(parts) > 1 else unit.id,
            regulation=source.key,
            kind=unit.kind,
            ref=unit.ref,
            title=unit.title,
            text=text,
            url=url,
        )
        for i, text in enumerate(parts, start=1)
    ]


def _split(blocks: list[str]) -> list[str]:
    """Group blocks greedily into parts of at most MAX_CHARS; later parts repeat the lead-in."""
    whole = "\n".join(blocks)
    if len(whole) <= MAX_CHARS:
        return [whole]
    lead_in = _lead_in(blocks[0])
    parts: list[str] = []
    current = blocks[0]
    for block in blocks[1:]:
        if len(current) + 1 + len(block) <= MAX_CHARS:
            current = f"{current}\n{block}"
        else:
            parts.append(current)
            current = f"{lead_in}\n{block}"
    parts.append(current)
    return parts


def _lead_in(block: str) -> str:
    if len(block) <= LEAD_IN_CHARS:
        return block
    return block[:LEAD_IN_CHARS].rstrip() + "…"
