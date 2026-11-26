"""§3 parse.py: XHTML -> list[Chunk], checked against the real fixtures (§3.6) and the rules."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from compliance_qa.models import Chunk
from compliance_qa.parse import LEAD_IN_CHARS, MAX_CHARS, parse_regulation
from compliance_qa.sources import eurlex_url, get_source

FIXTURES = Path(__file__).resolve().parent / "fixtures"
XHTML_NS = "http://www.w3.org/1999/xhtml"
PART_SUFFIX = re.compile(r":part(\d+)$")
CELEX = {"GDPR": "32016R0679", "AI_ACT": "32024R1689"}

GDPR_TITLE_17 = "Right to erasure (‘right to be forgotten’)"
GDPR_LEAD_4 = "For the purposes of this Regulation:"
AI_LEAD_5_1 = "1. The following AI practices shall be prohibited:"
AI_LEAD_ANNEX_III = (
    "High-risk AI systems pursuant to Article 6(2) are the AI systems listed in any of the "
    "following areas:"
)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def unit_of(chunk_id: str) -> str:
    return PART_SUFFIX.sub("", chunk_id)


def part_no(chunk_id: str) -> int | None:
    m = PART_SUFFIX.search(chunk_id)
    return int(m.group(1)) if m else None


def anchor_of(chunk_id: str) -> str:
    return chunk_id.split(":")[1]


def units(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    out: dict[str, list[Chunk]] = {}
    for c in chunks:
        out.setdefault(unit_of(c.id), []).append(c)
    return out


def unit_sequence(chunks: list[Chunk]) -> list[str]:
    seq: list[str] = []
    for c in chunks:
        u = unit_of(c.id)
        if not seq or seq[-1] != u:
            seq.append(u)
    return seq


def body_lines(parts: list[Chunk]) -> list[str]:
    """Block lines of a (possibly split) unit, without the repeated lead-in of later parts."""
    lines: list[str] = []
    for i, part in enumerate(parts):
        part_lines = part.text.split("\n")
        lines.extend(part_lines if i == 0 else part_lines[1:])
    return lines


def by_id(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {c.id: c for c in chunks}


@pytest.fixture(scope="module")
def gdpr() -> list[Chunk]:
    return parse_regulation((FIXTURES / "gdpr_excerpt.xhtml").read_bytes(), get_source("GDPR"))


@pytest.fixture(scope="module")
def ai_act() -> list[Chunk]:
    return parse_regulation((FIXTURES / "ai_act_excerpt.xhtml").read_bytes(), get_source("AI_ACT"))


@pytest.fixture(scope="module", params=["GDPR", "AI_ACT"])
def parsed(request) -> tuple[str, list[Chunk]]:
    key = request.param
    name = "gdpr_excerpt.xhtml" if key == "GDPR" else "ai_act_excerpt.xhtml"
    return key, parse_regulation((FIXTURES / name).read_bytes(), get_source(key))


# --------------------------------------------------------------------------------------
# constants and input types
# --------------------------------------------------------------------------------------


def test_constants():
    assert MAX_CHARS == 1800
    assert LEAD_IN_CHARS == 300


def test_returns_list_of_chunks(gdpr):
    assert isinstance(gdpr, list)
    assert gdpr
    assert all(isinstance(c, Chunk) for c in gdpr)


def test_str_and_bytes_input_give_identical_result():
    raw = (FIXTURES / "gdpr_excerpt.xhtml").read_bytes()
    src = get_source("GDPR")
    assert parse_regulation(raw.decode("utf-8"), src) == parse_regulation(raw, src)


# --------------------------------------------------------------------------------------
# invariants on both fixtures
# --------------------------------------------------------------------------------------


def test_ids_are_unique(parsed):
    _, chunks = parsed
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_every_chunk_is_well_formed(parsed):
    key, chunks = parsed
    for c in chunks:
        anchor = anchor_of(c.id)
        assert c.id.startswith(f"{key}:"), c.id
        assert c.regulation == key, c.id
        assert c.url == eurlex_url(CELEX[key], anchor), c.id
        assert c.text, c.id
        if anchor.startswith("rct_"):
            assert c.kind == "recital", c.id
            assert c.title == "", c.id
        elif anchor.startswith("art_"):
            assert c.kind == "article", c.id
            assert c.title, c.id
        else:
            assert anchor.startswith("anx_"), c.id
            assert c.kind == "annex", c.id


def test_text_normalisation_rules_hold(parsed):
    _, chunks = parsed
    for c in chunks:
        assert "\xa0" not in c.text, c.id
        assert "  " not in c.text, c.id
        assert "\t" not in c.text and "\r" not in c.text, c.id
        assert not re.search(r"\s[;,.:]", c.text), (c.id, re.search(r".{20}\s[;,.:]", c.text))
        for line in c.text.split("\n"):
            assert line, c.id
            assert line == line.strip(), c.id
        assert "\xa0" not in c.title and "  " not in c.title


def test_split_parts_are_numbered_contiguous_and_share_unit_fields(parsed):
    _, chunks = parsed
    seq = unit_sequence(chunks)
    assert len(seq) == len(set(seq)), "parts of one unit must be adjacent"
    for unit, parts in units(chunks).items():
        numbers = [part_no(p.id) for p in parts]
        if numbers == [None]:
            continue
        assert None not in numbers, unit
        assert numbers == list(range(1, len(parts) + 1)), unit
        assert len(parts) >= 2, unit
        assert len({(p.ref, p.title, p.kind, p.url, p.regulation) for p in parts}) == 1, unit


def test_no_chunk_over_max_chars_unless_single_block(parsed):
    _, chunks = parsed
    for c in chunks:
        if len(c.text) <= MAX_CHARS:
            continue
        n = part_no(c.id)
        body = c.text if n in (None, 1) else c.text.split("\n", 1)[1]
        assert "\n" not in body, f"{c.id} is {len(c.text)} chars and holds several blocks"


def test_units_are_split_only_when_longer_than_max_chars(parsed):
    _, chunks = parsed
    for unit, parts in units(chunks).items():
        whole = "\n".join(body_lines(parts))
        if len(parts) == 1 and part_no(parts[0].id) is None:
            assert len(parts[0].text) <= MAX_CHARS or "\n" not in parts[0].text, unit
        else:
            assert len(whole) > MAX_CHARS, unit


def test_grouping_is_greedy(parsed):
    _, chunks = parsed
    for parts in units(chunks).values():
        for prev, nxt in zip(parts, parts[1:], strict=False):
            next_first_block = nxt.text.split("\n")[1]
            assert len(prev.text) + 1 + len(next_first_block) > MAX_CHARS, (
                f"{nxt.id}: first block would still have fitted into {prev.id}"
            )


def test_later_parts_repeat_the_lead_in(parsed):
    _, chunks = parsed
    for parts in units(chunks).values():
        if len(parts) < 2:
            continue
        lead = parts[0].text.split("\n")[0]
        for part in parts[1:]:
            first = part.text.split("\n")[0]
            if len(lead) <= LEAD_IN_CHARS:
                assert first == lead, part.id
            else:
                assert first.endswith("…"), part.id
                assert lead.startswith(first[:-1].rstrip()), part.id
                assert LEAD_IN_CHARS - 15 <= len(first) <= LEAD_IN_CHARS + 1, part.id


# --------------------------------------------------------------------------------------
# GDPR fixture facts (§3.6)
# --------------------------------------------------------------------------------------


def test_gdpr_document_order(gdpr):
    assert unit_sequence(gdpr) == [
        "GDPR:rct_1",
        "GDPR:rct_65",
        "GDPR:art_4",
        "GDPR:art_17:p1",
        "GDPR:art_17:p2",
        "GDPR:art_17:p3",
        "GDPR:art_99:p1",
        "GDPR:art_99:p2",
    ]


def test_gdpr_recitals(gdpr):
    chunks = by_id(gdpr)
    r1, r65 = chunks["GDPR:rct_1"], chunks["GDPR:rct_65"]
    assert (r1.ref, r65.ref) == ("GDPR Recital 1", "GDPR Recital 65")
    assert (r1.kind, r1.title) == ("recital", "")
    assert r1.text == (
        "The protection of natural persons in relation to the processing of personal data is a "
        "fundamental right. Article 8(1) of the Charter of Fundamental Rights of the European "
        "Union (the ‘Charter’) and Article 16(1) of the Treaty on the Functioning of the European "
        "Union (TFEU) provide that everyone has the right to the protection of personal data "
        "concerning him or her."
    )
    assert r65.text.startswith("A data subject should have the right")
    assert r65.text.endswith("or for the establishment, exercise or defence of legal claims.")
    assert r65.url == (
        "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679#rct_65"
    )


def test_gdpr_article_17_has_exactly_three_paragraph_chunks(gdpr):
    art17 = [c for c in gdpr if c.id.startswith("GDPR:art_17")]
    assert [c.id for c in art17] == ["GDPR:art_17:p1", "GDPR:art_17:p2", "GDPR:art_17:p3"]
    assert [c.ref for c in art17] == ["GDPR Art. 17(1)", "GDPR Art. 17(2)", "GDPR Art. 17(3)"]
    for c in art17:
        assert c.title == GDPR_TITLE_17
        assert c.kind == "article"
        assert c.url == (
            "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679#art_17"
        )


def test_gdpr_article_17_paragraph_1_text(gdpr):
    text = by_id(gdpr)["GDPR:art_17:p1"].text
    assert (
        "(a) the personal data are no longer necessary in relation to the purposes for which "
        "they were collected or otherwise processed;"
    ) in text
    assert text == "\n".join(
        [
            "1. The data subject shall have the right to obtain from the controller the erasure of "
            "personal data concerning him or her without undue delay and the controller shall "
            "have the obligation to erase personal data without undue delay where one of the "
            "following grounds applies:",
            "(a) the personal data are no longer necessary in relation to the purposes for which "
            "they were collected or otherwise processed;",
            "(b) the data subject withdraws consent on which the processing is based according to "
            "point (a) of Article 6(1), or point (a) of Article 9(2), and where there is no other "
            "legal ground for the processing;",
            "(c) the data subject objects to the processing pursuant to Article 21(1) and there "
            "are no overriding legitimate grounds for the processing, or the data subject objects "
            "to the processing pursuant to Article 21(2);",
            "(d) the personal data have been unlawfully processed;",
            "(e) the personal data have to be erased for compliance with a legal obligation in "
            "Union or Member State law to which the controller is subject;",
            "(f) the personal data have been collected in relation to the offer of information "
            "society services referred to in Article 8(1).",
        ]
    )


def test_gdpr_heading_and_title_are_not_body_text(gdpr):
    for c in gdpr:
        assert "Article 17" not in c.text, c.id
        assert GDPR_TITLE_17 not in c.text, c.id
    assert by_id(gdpr)["GDPR:art_17:p2"].text.startswith(
        "2. Where the controller has made the personal data public"
    )
    assert by_id(gdpr)["GDPR:art_17:p3"].text.startswith(
        "3. Paragraphs 1 and 2 shall not apply to the extent that processing is necessary:\n"
        "(a) for exercising the right of freedom of expression and information;"
    )


def test_gdpr_article_17_has_no_unnumbered_unit(gdpr):
    assert "GDPR:art_17" not in by_id(gdpr)


def test_gdpr_article_99_has_exactly_two_chunks(gdpr):
    art99 = [c for c in gdpr if c.id.startswith("GDPR:art_99")]
    assert [c.id for c in art99] == ["GDPR:art_99:p1", "GDPR:art_99:p2"]
    assert [c.ref for c in art99] == ["GDPR Art. 99(1)", "GDPR Art. 99(2)"]
    assert {c.title for c in art99} == {"Entry into force and application"}
    assert art99[0].text == (
        "1. This Regulation shall enter into force on the twentieth day following that of its "
        "publication in the Official Journal of the European Union."
    )
    assert art99[1].text == "2. It shall apply from 25 May 2018."


def test_gdpr_article_4_is_split_into_parts(gdpr):
    parts = [c for c in gdpr if unit_of(c.id) == "GDPR:art_4"]
    assert len(parts) >= 2
    assert [c.id for c in parts] == [f"GDPR:art_4:part{i}" for i in range(1, len(parts) + 1)]
    assert "GDPR:art_4" not in by_id(gdpr)
    for c in parts:
        assert c.ref == "GDPR Art. 4"
        assert c.title == "Definitions"
        assert c.kind == "article"
        assert c.url.endswith("#art_4")
        assert len(c.text) <= MAX_CHARS
    assert parts[0].text.startswith(GDPR_LEAD_4 + "\n(1) ‘personal data’ means")
    for c in parts[1:]:
        assert c.text.startswith(GDPR_LEAD_4 + "\n"), c.id


def test_gdpr_article_4_definitions_each_appear_once_in_order(gdpr):
    parts = [c for c in gdpr if unit_of(c.id) == "GDPR:art_4"]
    lines = body_lines(parts)
    assert lines[0] == GDPR_LEAD_4
    definitions = lines[1:]
    assert len(definitions) == 26
    for n, line in enumerate(definitions, start=1):
        assert line.startswith(f"({n}) ‘"), (n, line[:60])


def test_footnote_reference_is_removed(gdpr):
    lines = body_lines([c for c in gdpr if unit_of(c.id) == "GDPR:art_4"])
    assert (
        "(25) ‘information society service’ means a service as defined in point (b) of "
        "Article 1(1) of Directive (EU) 2015/1535 of the European Parliament and of the Council;"
    ) in lines
    text = "\n".join(lines)
    assert "of the European Parliament and of the Council;" in text
    assert "Council (19)" not in text
    assert "Council(19)" not in text
    assert "Council 19" not in text
    assert "Council ;" not in text


# --------------------------------------------------------------------------------------
# AI Act fixture facts (§3.6)
# --------------------------------------------------------------------------------------


def test_ai_act_document_order(ai_act):
    assert unit_sequence(ai_act) == (
        ["AI_ACT:rct_1"]
        + [f"AI_ACT:art_5:p{m}" for m in range(1, 9)]
        + [f"AI_ACT:art_50:p{m}" for m in range(1, 8)]
        + ["AI_ACT:anx_III"]
    )


def test_ai_act_recital_1(ai_act):
    r1 = by_id(ai_act)["AI_ACT:rct_1"]
    assert r1.ref == "AI Act Recital 1"
    assert r1.kind == "recital"
    assert r1.title == ""
    assert r1.text.startswith("The purpose of this Regulation is to improve the functioning")
    assert r1.url == (
        "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689#rct_1"
    )


def test_ai_act_article_5_paragraphs(ai_act):
    art5 = [c for c in ai_act if c.id.startswith("AI_ACT:art_5:")]
    refs = []
    for c in art5:
        if c.ref not in refs:
            refs.append(c.ref)
    assert refs == [f"AI Act Art. 5({m})" for m in range(1, 9)]
    for c in art5:
        assert c.title == "Prohibited AI practices"
        assert c.url == (
            "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689#art_5"
        )
    assert "AI_ACT:art_5" not in by_id(ai_act)


def test_ai_act_article_5_paragraph_1_is_split_with_lead_in(ai_act):
    parts = [c for c in ai_act if unit_of(c.id) == "AI_ACT:art_5:p1"]
    assert len(parts) >= 2
    assert [c.id for c in parts] == [f"AI_ACT:art_5:p1:part{i}" for i in range(1, len(parts) + 1)]
    assert "AI_ACT:art_5:p1" not in by_id(ai_act)
    assert all(c.ref == "AI Act Art. 5(1)" for c in parts)
    assert parts[0].text.startswith(AI_LEAD_5_1 + "\n(a) the placing on the market")
    for c in parts[1:]:
        assert c.text.startswith(AI_LEAD_5_1 + "\n"), c.id
    lines = body_lines(parts)
    assert lines[0] == AI_LEAD_5_1
    assert [line[:4] for line in lines[1:9]] == [f"({x}) " for x in "abcdefgh"]
    assert lines[9].startswith("Point (h) of the first subparagraph is without prejudice")
    assert len(lines) == 10


def test_ai_act_article_5_paragraph_2_is_not_split(ai_act):
    p2 = by_id(ai_act)["AI_ACT:art_5:p2"]
    assert p2.ref == "AI Act Art. 5(2)"
    assert p2.text.startswith("2. The use of ‘real-time’ remote biometric identification systems")
    assert not any(c.id.startswith("AI_ACT:art_5:p2:part") for c in ai_act)


def test_ai_act_long_lead_in_is_cut_on_later_parts(ai_act):
    # Art. 5(3) is two blocks (933 + 882 chars) -> longer than MAX_CHARS -> split, and its
    # first block is longer than LEAD_IN_CHARS, so the repeated lead-in is cut and gets "…".
    parts = [c for c in ai_act if unit_of(c.id) == "AI_ACT:art_5:p3"]
    assert [c.id for c in parts] == ["AI_ACT:art_5:p3:part1", "AI_ACT:art_5:p3:part2"]
    first_block = parts[0].text
    assert first_block.startswith("3. For the purposes of paragraph 1, first subparagraph")
    assert "\n" not in first_block
    lead, rest = parts[1].text.split("\n", 1)
    assert lead.endswith("…")
    assert first_block.startswith(lead[:-1].rstrip())
    assert LEAD_IN_CHARS - 15 <= len(lead) <= LEAD_IN_CHARS + 1
    assert rest.startswith("The competent judicial authority or an independent administrative")


def test_ai_act_article_50(ai_act):
    art50 = [c for c in ai_act if c.id.startswith("AI_ACT:art_50")]
    assert [c.id for c in art50] == [f"AI_ACT:art_50:p{m}" for m in range(1, 8)]
    assert [c.ref for c in art50] == [f"AI Act Art. 50({m})" for m in range(1, 8)]
    assert {c.title for c in art50} == {
        "Transparency obligations for providers and deployers of certain AI systems"
    }
    p4 = by_id(ai_act)["AI_ACT:art_50:p4"]
    first, second = p4.text.split("\n")
    assert first.startswith("4. Deployers of an AI system that generates or manipulates image")
    assert second.startswith("Deployers of an AI system that generates or manipulates text")


def test_ai_act_annex_iii(ai_act):
    parts = [c for c in ai_act if unit_of(c.id) == "AI_ACT:anx_III"]
    assert len(parts) >= 2
    assert [c.id for c in parts] == [f"AI_ACT:anx_III:part{i}" for i in range(1, len(parts) + 1)]
    for c in parts:
        assert c.ref == "AI Act Annex III"
        assert c.title == "High-risk AI systems referred to in Article 6(2)"
        assert c.kind == "annex"
        assert c.url == (
            "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689#anx_III"
        )
        assert "ANNEX III" not in c.text
    assert parts[0].text.startswith(AI_LEAD_ANNEX_III + "\n1. Biometrics")
    for c in parts[1:]:
        assert c.text.startswith(AI_LEAD_ANNEX_III + "\n"), c.id
    lines = body_lines(parts)
    assert lines[0] == AI_LEAD_ANNEX_III
    starts = [
        "1. Biometrics",
        "2. Critical infrastructure",
        "3. Education and vocational training",
        "4. Employment, workers’ management",
        "5. Access to and enjoyment of essential private services",
        "6. Law enforcement",
        "7. Migration, asylum and border control management",
        "8. Administration of justice and democratic processes",
    ]
    assert len(lines) == 1 + len(starts)
    for line, start in zip(lines[1:], starts, strict=True):
        assert line.startswith(start), (start, line[:60])
    assert "(a) remote biometric identification systems" in lines[1]


# --------------------------------------------------------------------------------------
# synthetic documents for rules the fixtures do not exercise
# --------------------------------------------------------------------------------------


def words(tag: str, n: int) -> str:
    return " ".join(f"{tag}{i:04d}" for i in range(1, n + 1))


def xhtml(*elements: str) -> bytes:
    body = "\n".join(elements)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<html xmlns="{XHTML_NS}"><body><div class="eli-container">\n{body}\n</div></body></html>'
    ).encode()


def p(text: str) -> str:
    return f'      <p class="oj-normal">{text}</p>'


def point(label: str, text: str) -> str:
    return (
        '      <table width="100%" border="0" cellspacing="0" cellpadding="0">\n'
        '        <col width="4%"/>\n        <col width="96%"/>\n'
        "        <tbody>\n          <tr>\n"
        f'            <td valign="top">\n              <p class="oj-normal">{label}</p>\n'
        "            </td>\n"
        f'            <td valign="top">\n              <p class="oj-normal">{text}</p>\n'
        "            </td>\n"
        "          </tr>\n        </tbody>\n      </table>"
    )


def article(n: int, title: str, *children: str) -> str:
    return (
        f'<div class="eli-subdivision" id="art_{n}">\n'
        f'    <p id="d1e{n}-1-1" class="oj-ti-art">Article {n}</p>\n'
        f'    <div class="eli-title" id="art_{n}.tit_1">\n'
        f'      <p class="oj-sti-art">{title}</p>\n'
        "    </div>\n" + "\n".join(children) + "\n</div>"
    )


def paragraph(n: int, m: int, *children: str) -> str:
    return f'    <div id="{n:03d}.{m:03d}">\n' + "\n".join(children) + "\n    </div>"


def recital(n: int, text: str) -> str:
    return f'<div class="eli-subdivision" id="rct_{n}">\n{point(f"({n})", text)}\n</div>'


def annex(roman: str, *children: str) -> str:
    return f'<div class="eli-container" id="anx_{roman}">\n' + "\n".join(children) + "\n</div>"


def doc_ti(text: str) -> str:
    return f'    <p class="oj-doc-ti">{text}</p>'


def test_synthetic_text_normalisation_and_footnotes():
    doc = xhtml(
        article(
            3,
            "Normalisation",
            p("Hello&#160;&#160;world ,  and\n         more ; done : yes . End"),
            p(
                'See Directive X <a id="ntc1-L_X" href="#ntr1-L_X">'
                '(<span class="oj-super oj-note-tag">1</span>)</a>; and Y.'
            ),
            p('As referred to in <a href="#art_5">Article 5</a>.'),
            point("(a)", "the first point;"),
        )
    )
    chunks = parse_regulation(doc, get_source("GDPR"))
    assert len(chunks) == 1
    c = chunks[0]
    assert c.id == "GDPR:art_3"
    assert c.ref == "GDPR Art. 3"
    assert c.title == "Normalisation"
    assert c.text == "\n".join(
        [
            "Hello world, and more; done: yes. End",
            "See Directive X; and Y.",
            "As referred to in Article 5.",
            "(a) the first point;",
        ]
    )


def test_synthetic_paragraph_numbers_and_unnumbered_unit():
    doc = xhtml(
        article(
            12,
            "Mixed",
            p("Member States shall provide for the following."),
            paragraph(12, 1, p("1. First paragraph.")),
            paragraph(12, 10, p("10. Tenth paragraph.")),
        ),
        article(
            13,
            "Only paragraphs",
            p("&#160;"),
            paragraph(13, 1, p("1. Sole paragraph.")),
        ),
    )
    chunks = by_id(parse_regulation(doc, get_source("AI_ACT")))
    assert set(chunks) == {
        "AI_ACT:art_12",
        "AI_ACT:art_12:p1",
        "AI_ACT:art_12:p10",
        "AI_ACT:art_13:p1",
    }
    assert chunks["AI_ACT:art_12"].ref == "AI Act Art. 12"
    assert chunks["AI_ACT:art_12"].text == "Member States shall provide for the following."
    assert chunks["AI_ACT:art_12:p1"].ref == "AI Act Art. 12(1)"
    assert chunks["AI_ACT:art_12:p10"].ref == "AI Act Art. 12(10)"
    assert chunks["AI_ACT:art_12:p10"].text == "10. Tenth paragraph."
    assert {c.title for c in chunks.values() if c.id.startswith("AI_ACT:art_12")} == {"Mixed"}
    assert chunks["AI_ACT:art_13:p1"].url.endswith("#art_13")


def test_synthetic_oversized_single_block_gets_its_own_uncut_part():
    lead = "The following rules apply:"
    a, b, c = words("alpha", 60), words("bravo", 250), words("charlie", 50)
    assert len(b) > MAX_CHARS
    doc = xhtml(article(9, "Big block", p(lead), p(a), p(b), p(c)))
    chunks = parse_regulation(doc, get_source("GDPR"))
    assert [ch.id for ch in chunks] == ["GDPR:art_9:part1", "GDPR:art_9:part2", "GDPR:art_9:part3"]
    assert [ch.text for ch in chunks] == [
        f"{lead}\n{a}",
        f"{lead}\n{b}",
        f"{lead}\n{c}",
    ]
    assert {ch.ref for ch in chunks} == {"GDPR Art. 9"}
    assert {ch.title for ch in chunks} == {"Big block"}


def test_synthetic_long_lead_in_is_cut_with_ellipsis():
    lead = "2. " + words("lima", 40)
    d, e = words("delta", 90), words("echo", 100)
    assert len(lead) > LEAD_IN_CHARS
    assert len(lead) + len(d) + 1 <= MAX_CHARS < len(lead) + len(d) + len(e) + 2
    doc = xhtml(
        article(
            10,
            "Cut lead-in",
            paragraph(10, 1, p("1. Short paragraph.")),
            paragraph(10, 2, p(lead), p(d), p(e)),
        )
    )
    chunks = parse_regulation(doc, get_source("GDPR"))
    assert [ch.id for ch in chunks] == [
        "GDPR:art_10:p1",
        "GDPR:art_10:p2:part1",
        "GDPR:art_10:p2:part2",
    ]
    assert chunks[0].text == "1. Short paragraph."
    assert chunks[1].text == f"{lead}\n{d}"
    cut, rest = chunks[2].text.split("\n")
    assert rest == e
    assert cut.endswith("…")
    assert lead.startswith(cut[:-1].rstrip())
    assert LEAD_IN_CHARS - 15 <= len(cut) <= LEAD_IN_CHARS + 1
    assert {ch.ref for ch in chunks[1:]} == {"GDPR Art. 10(2)"}


def test_synthetic_recitals_number_stripped_and_never_cut():
    long_text = words("recital", 220)
    assert len(long_text) > MAX_CHARS
    doc = xhtml(recital(7, "Some text (7) inside."), recital(8, long_text))
    chunks = parse_regulation(doc, get_source("GDPR"))
    assert [c.id for c in chunks] == ["GDPR:rct_7", "GDPR:rct_8"]
    assert chunks[0].text == "Some text (7) inside."
    assert chunks[0].ref == "GDPR Recital 7"
    assert chunks[1].text == long_text
    assert chunks[1].url.endswith("#rct_8")


def test_synthetic_annex_without_second_heading_has_empty_title():
    doc = xhtml(
        recital(1, "A recital."),
        article(1, "Subject matter", paragraph(1, 1, p("1. Text."))),
        annex("II", doc_ti("ANNEX II"), p("Body of the annex.")),
    )
    chunks = parse_regulation(doc, get_source("AI_ACT"))
    assert [c.id for c in chunks] == ["AI_ACT:rct_1", "AI_ACT:art_1:p1", "AI_ACT:anx_II"]
    anx = chunks[2]
    assert anx.ref == "AI Act Annex II"
    assert anx.kind == "annex"
    assert anx.title == ""
    assert anx.text == "Body of the annex."
    assert anx.url == (
        "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689#anx_II"
    )


def test_synthetic_footnote_after_a_sibling_element_keeps_the_tail_text():
    doc = xhtml(
        article(
            5,
            "Notes",
            p(
                'See <span class="oj-italic">Directive X</span> of the Council '
                '<a id="ntc2-L_X" href="#ntr2-L_X">'
                '(<span class="oj-super oj-note-tag">2</span>)</a>'
                "; and the rest."
            ),
            p(
                "First <span>A</span> tail "
                '<a href="#ntr3-L_X">(<span class="oj-super oj-note-tag">3</span>)</a> and '
                '<a href="#ntr4-L_X">(<span class="oj-super oj-note-tag">4</span>)</a>'
                ", then the end."
            ),
            p(
                '<span class="oj-italic">Regulation Y</span>'
                '<a href="#ntr5-L_X">(<span class="oj-super oj-note-tag">5</span>)</a>.'
            ),
        )
    )
    chunks = parse_regulation(doc, get_source("GDPR"))
    assert [c.id for c in chunks] == ["GDPR:art_5"]
    assert chunks[0].text == "\n".join(
        [
            "See Directive X of the Council; and the rest.",
            "First A tail and, then the end.",
            "Regulation Y.",
        ]
    )
