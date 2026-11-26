"""§12.3 static/index.html: static checks of the one-page UI (no browser needed)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def html() -> str:
    import compliance_qa

    path = Path(compliance_qa.__file__).resolve().parent / "static" / "index.html"
    assert path.is_file(), f"missing UI file: {path}"
    return path.read_text(encoding="utf-8")


def test_header_subtitle_and_footer(html):
    assert "Compliance Q&amp;A" in html or "Compliance Q&A" in html
    assert "GDPR and EU AI Act, answered with citations" in html
    assert (
        "Answers are generated from the official text and may be incomplete. Not legal advice."
        in html
    )


def test_source_links_and_quote_badges(html):
    assert "Read on EUR-Lex" in html
    assert "_blank" in html
    assert "noopener" in html
    assert "verified quote" in html
    assert "quote not found in source" in html


def test_regulation_selector_offers_all_gdpr_and_ai_act(html):
    assert re.search(r"<select\b", html, re.I)
    for label in ("All", "GDPR", "AI Act"):
        assert re.search(rf"<option[^>]*>\s*{re.escape(label)}\s*</option>", html), label


def test_calls_the_api(html):
    assert "/ask" in html


def test_no_external_resources(html):
    assert not re.search(r"<script[^>]+src\s*=\s*[\"']?(https?:)?//", html, re.I)
    assert not re.search(r"<link[^>]+href\s*=\s*[\"']?(https?:)?//", html, re.I)
    assert not re.search(r"@import\s+(url\()?[\"']?(https?:)?//", html, re.I)


def test_untrusted_text_is_never_inserted_as_html(html):
    assert "textContent" in html or "createTextNode" in html
    assert "insertAdjacentHTML" not in html
    assert not re.search(r"\.outerHTML\s*\+?=", html)
    assert "document.write" not in html
    # innerHTML may only ever be assigned a fixed literal (e.g. clearing with "")
    for m in re.finditer(r"\.innerHTML\s*(\+?=)\s*([^;\n]*)", html):
        operator, rhs = m.group(1), m.group(2).strip()
        assert operator == "=", f"innerHTML concatenation: {m.group(0)}"
        literal = re.fullmatch(r"(\"[^\"\\]*\"|'[^'\\]*'|`[^`$\\]*`)", rhs)
        assert literal, f"innerHTML assigned a non-literal value: {m.group(0)}"


def test_source_links_are_restricted_to_eur_lex(html):
    guards = [
        r"startsWith\(\s*[\"'`]https://eur-lex\.europa\.eu/[\"'`]\s*\)",
        r"/\^https:\\/\\/eur-lex\\\.europa\\\.eu\\//",
        r"indexOf\(\s*[\"'`]https://eur-lex\.europa\.eu/[\"'`]\s*\)\s*===\s*0",
        r"origin\s*===\s*[\"'`]https://eur-lex\.europa\.eu[\"'`]",
    ]
    assert any(re.search(g, html) for g in guards), "no https://eur-lex.europa.eu/ URL guard found"


# --------------------------------------------------------------------------------------
# §16 UI fixes (static checks)
# --------------------------------------------------------------------------------------


def _css(html: str) -> str:
    return "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", html, re.S | re.I))


def _js(html: str) -> str:
    return "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", html, re.S | re.I))


def _rules(css: str) -> list[tuple[str, dict[str, str]]]:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = []
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        decls = {}
        for decl in body.split(";"):
            if ":" in decl:
                name, value = decl.split(":", 1)
                decls[name.strip().lower()] = value.strip()
        rules.append((selector.strip(), decls))
    return rules


def _custom_properties(rules) -> dict[str, str]:
    props = {}
    for _, decls in rules:
        props.update({k: v for k, v in decls.items() if k.startswith("--")})
    return props


def _radius_px(value: str, props: dict[str, str]) -> list[float]:
    """All lengths in a border-radius value, in px (rem/em counted as 16px; % is infinite)."""
    for _ in range(5):
        value = re.sub(
            r"var\(\s*(--[\w-]+)\s*(?:,[^)]*)?\)", lambda m: props.get(m.group(1), ""), value
        )
    lengths = []
    for number, unit in re.findall(r"(-?\d*\.?\d+)\s*(px|rem|em|%)?", value.replace("/", " ")):
        n = float(number)
        lengths.append(
            n * 16 if unit in ("rem", "em") else float("inf") if unit == "%" and n > 0 else n
        )
    return lengths


def _functions(js: str) -> dict[str, str]:
    """name -> body of `function name(...) {...}` and `const name = (...) => {...}`."""
    out = {}
    pattern = re.compile(
        r"function\s+(\w+)\s*\([^)]*\)\s*\{|(?:const|let|var)\s+(\w+)\s*=\s*"
        r"(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>\s*\{"
    )
    for m in pattern.finditer(js):
        depth, i = 1, m.end()
        while depth and i < len(js):
            depth += {"{": 1, "}": -1}.get(js[i], 0)
            i += 1
        out[m.group(1) or m.group(2)] = js[m.end() : i]
    return out


NOWRAP_JS = re.compile(r"whiteSpace\s*=\s*[\"'`]nowrap|white-space\s*:\s*nowrap|\\u2060|⁠", re.I)


def test_marker_groups_are_kept_on_one_line(html):
    rules = _rules(_css(html))
    nowrap_classes = {
        cls
        for selector, decls in rules
        if decls.get("white-space", "").lower() == "nowrap"
        for cls in re.findall(r"\.([\w-]+)", selector)
    }
    functions = _functions(_js(html))
    # the code that turns [n] markers into links, plus the helpers it calls
    marker_code = [body for body in functions.values() if re.search(r"\\\[\(?\\d", body)]
    assert marker_code, "no code that parses [n] markers found"
    related = list(marker_code)
    for body in marker_code:
        for name in re.findall(r"\b(\w+)\s*\(", body):
            if name in functions:
                related.append(functions[name])
    code = "\n".join(related)
    uses_nowrap_class = any(
        re.search(rf"[\"'`\s]{re.escape(cls)}[\"'`\s]", code) for cls in nowrap_classes
    )
    assert uses_nowrap_class or NOWRAP_JS.search(code), (
        "the marker rendering code does not keep the word, its markers and the following "
        "punctuation together (e.g. a white-space: nowrap wrapper)"
    )


def test_example_chips_are_left_aligned_rounded_rectangles(html):
    rules = _rules(_css(html))
    props = _custom_properties(rules)
    chip_rules = [(s, d) for s, d in rules if "chip" in s.lower()]
    assert chip_rules, "no CSS rule for the example chips"
    radii = [
        length
        for _, decls in chip_rules
        for name, value in decls.items()
        if "radius" in name
        for length in _radius_px(value, props)
    ]
    assert all(r <= 16 for r in radii), radii
    aligns = [d["text-align"].lower() for s, d in chip_rules if "text-align" in d and ":" not in s]
    assert aligns and all(a in ("left", "start") for a in aligns), aligns


def test_favicon_is_an_inline_data_url(html):
    head = re.search(r"<head\b.*?</head>", html, re.S | re.I)
    assert head, "no <head>"
    links = re.findall(r"<link\b[^>]*>", head.group(0), re.I)
    assert any(
        re.search(r"\brel\s*=\s*[\"'][^\"']*\bicon\b[^\"']*[\"']", link, re.I)
        and re.search(r"\bhref\s*=\s*[\"']data:,[\"']", link, re.I)
        for link in links
    ), links


# --------------------------------------------------------------------------------------
# §17: exact example chips
# --------------------------------------------------------------------------------------

CHIPS = [
    "Can a customer make us delete their data?",
    "We use AI to screen job applications. Is that high-risk?",
    "How quickly must we report a data breach to the regulator?",
]


def test_example_chips_have_the_exact_texts_in_order(html):
    found = [
        " ".join(re.sub(r"<[^>]+>", "", inner).split())
        for _, inner in re.findall(
            r"<(\w+)\b[^>]*\bclass\s*=\s*[\"'][^\"']*\bchip\b[^\"']*[\"'][^>]*>(.*?)</\1>",
            html,
            re.S | re.I,
        )
    ]
    if found:  # chips written in the HTML
        assert found == CHIPS
    else:  # chips generated by the script from a list
        positions = [html.find(text) for text in CHIPS]
        assert all(p >= 0 for p in positions), positions
        assert positions == sorted(positions)


# --------------------------------------------------------------------------------------
# §16 (round 2): run the page's marker code in node and inspect the DOM it builds
# --------------------------------------------------------------------------------------

# A tiny DOM, just enough for code that builds elements with createElement / createTextNode.
NODE_HARNESS = r"""
const vm = require("vm");
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
class Text { constructor(d) { this.nodeType = 3; this.data = String(d); }
  get textContent() { return this.data; } set textContent(v) { this.data = String(v); } }
class Element {
  constructor(tag) { this.nodeType = 1; this.tagName = String(tag).toUpperCase();
    this.childNodes = []; this.attributes = {}; this.style = {}; this.className = "";
    this.dataset = {}; this.hidden = false; }
  get children() { return this.childNodes.filter((n) => n.nodeType === 1); }
  _wrap(items) { return items.map((i) => (typeof i === "object" && i !== null ? i : new Text(i))); }
  append(...items) { this.childNodes.push(...this._wrap(items)); }
  prepend(...items) { this.childNodes.unshift(...this._wrap(items)); }
  appendChild(n) { this.childNodes.push(n); return n; }
  replaceChildren(...items) { this.childNodes = this._wrap(items); }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(""); }
  set textContent(v) { this.childNodes = v === "" || v == null ? [] : [new Text(v)]; }
  get innerText() { return this.textContent; }
  setAttribute(k, v) { this.attributes[k] = String(v);
    if (k === "class") this.className = String(v);
    if (k === "style") for (const part of String(v).split(";")) {
      const [name, value] = part.split(":");
      if (name && value) this.style[name.trim()] = value.trim(); } }
  getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; }
  addEventListener() {} removeEventListener() {}
  get classList() { const el = this; const list = () => el.className.split(/\s+/).filter(Boolean);
    return { add: (...c) => { el.className = [...new Set([...list(), ...c])].join(" "); },
             remove: (...c) => { el.className = list().filter((x) => !c.includes(x)).join(" "); },
             contains: (c) => list().includes(c), toggle: () => {} }; }
}
const document = { createElement: (t) => new Element(t), createTextNode: (d) => new Text(d),
  createDocumentFragment: () => new Element("#fragment"), getElementById: () => null,
  querySelector: () => null, querySelectorAll: () => [] };
const context = vm.createContext({ document, console });
for (const source of input.functions) {
  try { vm.runInContext(source, context); } catch (e) { /* not needed for markers */ }
}
const valid = new Set(input.valid);
valid.includes = (n) => valid.has(Number(n));
function ser(n) {
  if (n.nodeType === 3) return { text: n.data };
  return { tag: n.tagName, cls: n.className, style: n.style, attrs: n.attributes,
           children: n.childNodes.map(ser) };
}
const results = {};
for (const name of input.candidates) {
  try {
    const out = vm.runInContext(name, context)(input.text, valid);
    if (out && typeof out === "object" && out.nodeType === 1) results[name] = ser(out);
  } catch (e) { results[name] = { error: String(e) }; }
}
process.stdout.write(JSON.stringify(results));
"""

GROUPING_TEXT = "Data can be erased [1], and kept [2][3]. Done [4]"


def _declarations(js: str) -> tuple[str, list[str]]:
    """Source of every function declaration / const arrow function, and the marker-parsing ones."""
    pattern = re.compile(
        r"(?:async\s+)?function\s+(\w+)\s*\([^)]*\)\s*\{|(?:const|let|var)\s+(\w+)\s*=\s*"
        r"(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>\s*\{"
    )
    sources, candidates = [], []
    for m in pattern.finditer(js):
        depth, i = 1, m.end()
        while depth and i < len(js):
            depth += {"{": 1, "}": -1}.get(js[i], 0)
            i += 1
        source = js[m.start() : i]
        name = m.group(1) or m.group(2)
        sources.append(source)
        if re.search(r"\\\[\(?\\d", source):
            candidates.append(name)
    return sources, candidates


def _is_nowrap(node: dict, nowrap_classes: set[str]) -> bool:
    style = {k.lower(): str(v).lower() for k, v in node.get("style", {}).items()}
    if "nowrap" in (style.get("whitespace", ""), style.get("white-space", "")):
        return True
    return bool(set(node.get("cls", "").split()) & nowrap_classes)


def _text(node: dict, markers: dict[int, str]) -> str:
    """Text of a node with every marker element replaced by {n}."""
    if "text" in node:
        return node["text"]
    if id(node) in markers:
        return "{" + markers[id(node)] + "}"
    return "".join(_text(c, markers) for c in node["children"])


def _markers(node: dict, found: dict, parents: dict, parent=None) -> None:
    if "text" in node:
        return
    parents[id(node)] = parent
    own = " ".join(c.get("text", "") for c in node["children"]).strip()
    if not any("tag" in c for c in node["children"]) and re.fullmatch(r"\[?(\d+)\]?", own):
        found[id(node)] = re.fullmatch(r"\[?(\d+)\]?", own).group(1)
    for child in node["children"]:
        _markers(child, found, parents, node)


@pytest.fixture(scope="module")
def rendered(html):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    functions, candidates = _declarations(_js(html))
    assert candidates, "no function in the page script parses [n] markers"
    payload = {
        "functions": functions,
        "candidates": candidates,
        "text": GROUPING_TEXT,
        "valid": [1, 2, 3, 4],
    }
    proc = subprocess.run(
        [node, "-e", NODE_HARNESS],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    results = {k: v for k, v in json.loads(proc.stdout).items() if "error" not in v}
    assert results, (
        "none of the marker functions could be called as f(text, validNumbers) and return an "
        f"element: {proc.stdout}"
    )
    nowrap_classes = {
        cls
        for selector, decls in _rules(_css(html))
        if decls.get("white-space", "").lower() == "nowrap"
        for cls in re.findall(r"\.([\w-]+)", selector)
    }
    return results, nowrap_classes


def test_marker_groups_keep_the_word_before_and_punctuation_after(rendered):
    results, nowrap_classes = rendered
    failures = {}
    for name, root in results.items():
        markers, parents = {}, {}
        _markers(root, markers, parents)
        problems = []
        if sorted(markers.values()) != ["1", "2", "3", "4"]:
            problems.append(f"markers found: {sorted(markers.values())}")
        groups = {}
        for marker_id in markers:
            node = parents[marker_id]
            while node is not None and not _is_nowrap(node, nowrap_classes):
                node = parents[id(node)]
            if node is None or node is root:
                problems.append(f"marker {markers[marker_id]} is not inside a nowrap group")
            else:
                groups[markers[marker_id]] = " ".join(_text(node, markers).split())
        expected = {
            "1": r"erased ?\{1\} ?,",
            "2": r"kept ?\{2\} ?\{3\} ?\.",
            "3": r"kept ?\{2\} ?\{3\} ?\.",
            "4": r"Done ?\{4\}",
        }
        for n, pattern in expected.items():
            group = groups.get(n)
            if group is not None and not re.search(pattern, group):
                problems.append(f"group of marker {n} is {group!r}, expected /{pattern}/")
            if group is not None and re.search(r"\b(Data|can|and)\b", group):
                problems.append(f"group of marker {n} is too wide: {group!r}")
        all_text = re.sub(r"\{\d\}", "", _text(root, markers))
        if "".join(all_text.split()) != "Datacanbeerased,andkept.Done":
            problems.append(f"text was changed: {all_text!r}")
        if not problems:
            return
        failures[name] = problems
    pytest.fail(
        f"no marker function keeps the word, its markers and the punctuation together: {failures}"
    )
