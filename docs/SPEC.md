# Compliance Q&A: build spec

Question answering over two EU regulations, the **GDPR** (Regulation (EU) 2016/679) and the **EU AI Act** (Regulation (EU) 2024/1689). A user asks a plain-English question. The system finds the relevant provisions with hybrid search, and Claude writes a short answer where every claim cites a numbered source. The system then checks those citations before showing them.

**Business problem:** compliance and product teams spend hours looking up what the law says ("can a customer make us delete their data?", "is our CV-screening tool high-risk?"). This tool gives an answer in seconds, and every sentence links to the exact article on EUR-Lex so a person can check it.

This document is the single source of truth for tests and code. Names, signatures and behaviour below are binding.

---

## 0. Layout

```
compliance-qa/
  pyproject.toml            # exists, do not change dependencies
  Makefile
  docker-compose.yml
  .env.example
  .github/workflows/ci.yml
  README.md
  docs/SPEC.md
  data/raw/<celex>.xhtml    # downloaded law texts (git-ignored)
  evals/retrieval.jsonl     # golden retrieval questions (written separately, not by the implementer)
  evals/answers.jsonl       # golden answer questions (written separately)
  evals/results/            # eval outputs (committed)
  src/compliance_qa/
    __init__.py             # exists
    models.py               # Chunk, Hit, ref_base
    sources.py              # Source registry + download
    parse.py                # XHTML -> list[Chunk]
    embed.py                # Embedder protocol + FastEmbedEmbedder
    rerank.py               # Reranker protocol + FastEmbedReranker
    store.py                # PgStore (Postgres + pgvector + full-text search)
    retrieve.py             # rrf_fuse + HybridRetriever
    llm.py                  # LLM protocol, LLMResult, LLMError, AnthropicLLM, ClaudeCodeLLM, make_llm
    answer.py               # prompts, schema, citation guardrails, QAService, Answer models
    evals.py                # retrieval + answer evaluation
    config.py               # Settings from environment
    wiring.py               # build_* functions that connect real components
    api.py                  # FastAPI app
    cli.py                  # `cqa` command
    static/index.html       # one-page UI
  tests/
    fixtures/gdpr_excerpt.xhtml     # exists: real excerpt (recitals 1, 65; articles 4, 17, 99)
    fixtures/ai_act_excerpt.xhtml   # exists: real excerpt (recital 1; articles 5, 50; annex III)
```

Python 3.11+. Type hints everywhere. No network, database or model download in the default test run (see §13).

---

## 1. models.py

```python
@dataclass(frozen=True)
class Chunk:
    id: str          # stable, e.g. "GDPR:art_17:p1"
    regulation: str  # Source.key: "GDPR" or "AI_ACT"
    kind: str        # "article" | "recital" | "annex"
    ref: str         # human citation, e.g. "GDPR Art. 17(1)"
    title: str       # article/annex title, "" for recitals
    text: str        # normalised legal text (see §3.4)
    url: str         # EUR-Lex deep link (see §3.5)

    @property
    def search_text(self) -> str: ...
```

- `search_text` is `f"{ref} {title}\n{text}"` when `title` is non-empty, else `f"{ref}\n{text}"`. It is what gets embedded, keyword-indexed and reranked.

```python
@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float                     # final score used for ordering (see §6)
    vector_rank: int | None = None   # 1-based rank in the vector list, None if absent
    keyword_rank: int | None = None  # 1-based rank in the keyword list, None if absent
    rerank_score: float | None = None
```

```python
def ref_base(ref: str) -> str
```
Strips a trailing paragraph number from article refs only: `"GDPR Art. 17(1)"` → `"GDPR Art. 17"`, `"AI Act Art. 5(1)"` → `"AI Act Art. 5"`. Anything else is returned unchanged: `"GDPR Art. 4"`, `"GDPR Recital 65"`, `"AI Act Annex III"`. Comparing article identity must use `ref_base` equality, never prefix matching (`"GDPR Art. 1"` must not match `"GDPR Art. 17"`).

---

## 2. sources.py

```python
@dataclass(frozen=True)
class Source:
    key: str    # "GDPR" | "AI_ACT"
    short: str  # used in refs: "GDPR" | "AI Act"
    name: str   # "General Data Protection Regulation" | "Artificial Intelligence Act"
    celex: str  # "32016R0679" | "32024R1689"

SOURCES: tuple[Source, ...]           # exactly the two above, in this order
def get_source(key: str) -> Source    # KeyError for unknown keys
def cellar_url(celex: str) -> str     # f"https://publications.europa.eu/resource/celex/{celex}"
def eurlex_url(celex: str, anchor: str) -> str
    # f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}#{anchor}"
def raw_path(data_dir: Path, source: Source) -> Path   # data_dir / "raw" / f"{celex}.xhtml"
def download(source: Source, data_dir: Path, *, force: bool = False,
             client: httpx.Client | None = None) -> Path
```

`download` fetches from the EU Publications Office **Cellar API** (the official machine-readable endpoint). It sends `Accept: application/xhtml+xml` and `Accept-Language: eng`, follows redirects, uses a 120 s timeout, and writes the bytes to `raw_path`. It creates parent directories. If the file already exists and `force` is false, it does nothing and returns the path. A non-2xx response or a body that doesn't contain `eli-subdivision` raises `RuntimeError` naming the CELEX number, and nothing is written. Never spoof a browser User-Agent and never scrape eur-lex.europa.eu directly. `client` is injectable for tests. When `None`, a client is created and closed inside the call.

---

## 3. parse.py

```python
MAX_CHARS: int = 1800      # soft size limit per chunk text
LEAD_IN_CHARS: int = 300   # max length of the repeated lead-in on split parts

def parse_regulation(xhtml: str | bytes, source: Source) -> list[Chunk]
```

Parses Cellar/EUR-Lex XHTML (namespace `http://www.w3.org/1999/xhtml`) using `lxml`. Output order is document order: recitals, then articles, then annexes, as they appear. Chunk ids are unique within the result.

### 3.1 Recitals
Every element with `id` matching `^rct_(\d+)$` gives **one** chunk:
- `kind="recital"`, `ref=f"{source.short} Recital {n}"`, `title=""`, `id=f"{source.key}:rct_{n}"`, anchor `rct_{n}`.
- Text is the recital text with the leading `(n)` number removed.

### 3.2 Articles
Every element with `id` matching `^art_(\d+)$` (not `art_N.tit_1`) is an article with number `n`.
- Title = normalised text of the descendant `p` with class `oj-sti-art`. The heading `p.oj-ti-art` ("Article 17") and the `div.eli-title` wrapper are not part of the body.
- Body = the article's direct children, minus the heading and title. A direct child `div` whose `id` matches `^\d{3}\.(\d{3})$` is a **numbered paragraph** `m` = `int` of the second group. It becomes its own unit with `ref=f"{short} Art. {n}({m})"` and `id=f"{key}:art_{n}:p{m}"`.
- All other body children (in order) form one **unnumbered unit** with `ref=f"{short} Art. {n}"` and `id=f"{key}:art_{n}"`. It is emitted only if it has non-empty text. (Example: GDPR Art. 4, "Definitions", has no numbered paragraphs, so the whole article is one unnumbered unit.)
- `kind="article"`, `title` = article title for every unit, anchor `art_{n}`.

### 3.3 Annexes
Every element with `id` matching `^anx_([IVXLC]+)$` gives an annex unit:
- `kind="annex"`, `ref=f"{short} Annex {roman}"`, `id=f"{key}:anx_{roman}"`, anchor `anx_{roman}`.
- Title = normalised text of the **second** `p.oj-doc-ti` child (the first is just "ANNEX III"). Use `""` if there is no second one.
- Body = direct children that are not `p.oj-doc-ti`.

### 3.4 Text rules
- Footnote references are removed completely. These are `a` elements whose `href` starts with `#ntr`, together with their `(`, `)` and the `span.oj-note-tag` inside. Example from GDPR Art. 4 point (25): the result must contain `of the European Parliament and of the Council;` (no `(19)`, no space before the `;`).
- A **block** is one direct child element of a unit's body (usually a `p` or a `table`). Block text = all text inside it, with ` ` turned into a space, whitespace runs collapsed to one space, whitespace before `; , . :` removed, then stripped. Table rows therefore read naturally: `(a) the personal data are no longer necessary …`.
- Unit text = non-empty block texts joined with `"\n"`.
- **Splitting:** if a unit's text is longer than `MAX_CHARS`, split it into parts by grouping consecutive blocks greedily (add the next block while the part stays ≤ `MAX_CHARS`). The first block of the unit is the **lead-in**. Every part after the first starts with the lead-in (cut to `LEAD_IN_CHARS` characters, adding `…` if cut) followed by `"\n"`. A single block longer than `MAX_CHARS` becomes its own part and is never cut mid-text. When a unit is split, every part gets the id suffix `:part{i}` (1-based, e.g. `GDPR:art_4:part1`, `GDPR:art_4:part2`). All parts keep the unit's `ref` and `title`. Units that are not split have no suffix.
- No chunk has empty text.

### 3.5 URL
`url = eurlex_url(source.celex, anchor)` where anchor is `art_{n}`, `rct_{n}` or `anx_{roman}` (article-level, even for paragraph chunks).

### 3.6 Facts the fixtures must satisfy
`tests/fixtures/gdpr_excerpt.xhtml` (source GDPR):
- Recitals 1 and 65 → `GDPR Recital 1`, `GDPR Recital 65`. Recital 65's text starts with `A data subject should have the right`.
- Art. 17 → exactly 3 chunks `GDPR Art. 17(1)`, `(2)`, `(3)`, title `Right to erasure (‘right to be forgotten’)` (typographic quotes as in the source). 17(1) contains `(a) the personal data are no longer necessary in relation to the purposes for which they were collected or otherwise processed;`.
- Art. 99 → exactly 2 chunks `GDPR Art. 99(1)`, `GDPR Art. 99(2)`.
- Art. 4 (about 8,650 characters, no numbered paragraphs) → split into several parts, all with ref `GDPR Art. 4` and title `Definitions`. Ids are `GDPR:art_4:part1`, `part2`, and so on. Each part after the first starts with `For the purposes of this Regulation:`.

`tests/fixtures/ai_act_excerpt.xhtml` (source AI_ACT):
- Art. 5 → paragraphs 1–8. 5(1) is about 4,700 characters, so it is split into parts whose ids are `AI_ACT:art_5:p1:part1`, `…:part2`, and so on. Every later part starts with `1. The following AI practices shall be prohibited:`.
- Art. 50 → paragraphs 1–7, title `Transparency obligations for providers and deployers of certain AI systems`.
- Annex III → ref `AI Act Annex III`, title `High-risk AI systems referred to in Article 6(2)`, split into parts.
- Recital 1 → `AI Act Recital 1`.

On the full real documents (`data/raw/`, slow/integration tests only): GDPR has articles 1–99 and recitals 1–173. The AI Act has articles 1–113, recitals 1–180 and annexes I–XIII.

---

## 4. embed.py

```python
class Embedder(Protocol):
    dim: int
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...

class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: str | None = None): ...
    dim: int  # 384 for the default model
```
Uses `fastembed.TextEmbedding`. Documents go through `passage_embed` and queries through `query_embed` (bge models need different handling for queries and passages). Returns plain `list[float]`. The model is loaded lazily on first use so importing the module is cheap.

## 5. rerank.py

```python
class Reranker(Protocol):
    def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...  # one score per text, same order

class FastEmbedReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir: str | None = None): ...
```
Uses `fastembed.rerank.cross_encoder.TextCrossEncoder`, loaded lazily. An empty `texts` returns `[]` without loading the model.

---

## 6. store.py

```python
def to_or_tsquery(query: str) -> str | None
```
Turns free text into a safe OR query for Postgres `to_tsquery`. It extracts tokens matching `[A-Za-z0-9]+`, lower-cases them and removes duplicates while keeping order, then joins them with `" | "`. For example, `"Right to be forgotten?"` → `"right | to | be | forgotten"`. Returns `None` if there are no tokens. Input like `"'); DROP TABLE x; --"` must yield only alphanumeric tokens.

```python
class PgStore:
    def __init__(self, dsn: str, dim: int, table: str = "chunks"): ...
    def init_schema(self) -> None
    def reset(self) -> None                      # DROP TABLE IF EXISTS, then init_schema
    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int
    def count(self, regulation: str | None = None) -> int
    def vector_search(self, embedding: Sequence[float], k: int,
                      regulation: str | None = None) -> list[tuple[Chunk, float]]
    def keyword_search(self, query: str, k: int,
                       regulation: str | None = None) -> list[tuple[Chunk, float]]
    def close(self) -> None
```
- `table` must match `^[a-z_][a-z0-9_]{0,62}$`. Otherwise the constructor raises `ValueError`. Build SQL identifiers with `psycopg.sql.Identifier` and pass every value as a parameter.
- Schema (created by `init_schema`, idempotent): `CREATE EXTENSION IF NOT EXISTS vector`. The table has columns `id text primary key, regulation text not null, kind text not null, ref text not null, title text not null, text text not null, url text not null, embedding vector(dim) not null`. Add a generated column `tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', ref || ' ' || title || ' ' || text)) STORED`. Indexes: HNSW on `embedding vector_cosine_ops`, GIN on `tsv`, btree on `regulation`.
- `upsert`: `len(chunks) == len(embeddings)`, otherwise `ValueError`. It does an insert-or-update on `id` and returns the number of rows written. Each embedding length must equal `dim`, otherwise `ValueError`.
- `vector_search`: orders by cosine distance (`<=>`). Score = `1 - distance`. Optional `regulation` filter.
- `keyword_search`: uses `to_or_tsquery`. If it returns `None`, the result is `[]` with no query sent. Otherwise `tsv @@ to_tsquery('english', %s)`, ordered by the **length-normalised** rank `ts_rank_cd(tsv, query, 2)` descending, then `id`. Score = that rank. Normalisation flag `2` divides by document length, so a long chunk that mentions a query word once no longer beats a short chunk that is about it. Without it, measured on the 55 golden questions, keyword hit@10 was 20.0% and hybrid hit@10 74.5% (below vector-only, 83.6%). With it, keyword hit@10 was 63.6% and hybrid hit@10 87.3%.
- Uses `pgvector.psycopg.register_vector`. One connection per store, autocommit.

---

## 7. retrieve.py

```python
def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]
```
Reciprocal Rank Fusion. An id at 1-based position `r` in a list adds `1 / (k + r)`. Scores are summed across lists. The result is sorted by `(-score, id)`. Empty input gives `[]`.

```python
MODES = ("vector", "keyword", "hybrid", "hybrid_rerank")

class HybridRetriever:
    def __init__(self, store, embedder: Embedder, reranker: Reranker | None = None,
                 candidates: int = 30, rrf_k: int = 60): ...
    def search(self, query: str, k: int = 8, regulation: str | None = None,
               mode: str = "hybrid_rerank") -> list[Hit]
```
- Unknown `mode` → `ValueError`. A blank query (after strip) → `[]` with no store calls.
- `vector`: `store.vector_search(embedder.embed_query(q), candidates, regulation)`. Hits keep the store order, `score` = similarity, `vector_rank` set.
- `keyword`: `store.keyword_search(q, candidates, regulation)`. Same pattern, `keyword_rank` set.
- `hybrid`: runs both, fuses the id lists with `rrf_fuse`, and keeps the first `candidates` fused ids. `score` = RRF score, with `vector_rank` and `keyword_rank` filled where present.
- `hybrid_rerank`: does `hybrid`, then, **if a reranker is set**, scores each candidate's `chunk.search_text` with it, sets `rerank_score`, and re-sorts by rerank score descending (ties keep the hybrid order). Here `score` = rerank score. With no reranker it behaves exactly like `hybrid`.
- Returns the first `k` hits.

---

## 8. llm.py

```python
class LLMError(Exception): ...

@dataclass(frozen=True)
class LLMResult:
    data: dict            # parsed JSON object that matches the schema
    model: str            # model that actually answered
    input_tokens: int | None = None
    output_tokens: int | None = None

class LLM(Protocol):
    name: str             # "anthropic" | "claude-code"
    def generate_json(self, system: str, user: str, schema: dict) -> LLMResult: ...
```

### 8.1 AnthropicLLM (production)
```python
class AnthropicLLM:
    name = "anthropic"
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium",
                 max_tokens: int = 16000, client=None): ...
```
- `client` defaults to `anthropic.Anthropic()` (reads `ANTHROPIC_API_KEY`), created lazily.
- One call: `client.beta.messages.create(model=…, max_tokens=…, system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], messages=[{"role": "user", "content": user}], output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}}, betas=["server-side-fallback-2026-07-01"], fallbacks="default")`.
- Never send `temperature`, `top_p`, `top_k` or a `thinking` budget. These return HTTP 400 on current models.
- `stop_reason == "refusal"` → `LLMError` (include `stop_details.category` if present). `stop_reason == "max_tokens"` → `LLMError`.
- Data = `json.loads` of the first content block with `type == "text"`. No text block or invalid JSON → `LLMError`.
- `model` = `response.model`. Tokens come from `response.usage.input_tokens` / `output_tokens`.
- Catches `anthropic.APIError` and re-raises it as `LLMError` (chained). The SDK already retries 429/5xx.

### 8.2 ClaudeCodeLLM (local development)
Uses the locally installed Claude Code CLI in headless mode, so the project runs on a laptop without an API key.
```python
class ClaudeCodeLLM:
    name = "claude-code"
    def __init__(self, model: str = "opus", binary: str = "claude", timeout_s: float = 300.0,
                 runner=None): ...
```
- Command (exact list, in this order):
  `[binary, "-p", "--system-prompt", system, "--json-schema", json.dumps(schema), "--output-format", "json", "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence", "--model", model]`
- The `user` prompt is passed on **stdin**, not as an argument.
- `runner(cmd: list[str], stdin: str, timeout_s: float) -> subprocess.CompletedProcess[str]` is injectable. The default runs `subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout_s, check=False)`.
- Errors → `LLMError`: binary not found (message says to install Claude Code or set `LLM_BACKEND=anthropic`), timeout, non-zero exit code (include the last 500 chars of stderr), stdout that isn't JSON, `is_error: true` (include `result`), missing or non-dict `structured_output`.
- Data = `structured_output`. `model` = the first key of `modelUsage` if present, else the `model` argument. Tokens come from `usage.input_tokens` / `usage.output_tokens` when present.

### 8.3 Factory
```python
def make_llm(settings: "Settings") -> LLM
```
`settings.llm_backend` is `"anthropic"`, `"claude-code"` or `"auto"`. `"auto"` means `"anthropic"` if `settings.anthropic_api_key` is set, else `"claude-code"`. Anything else → `ValueError`.

---

## 9. answer.py

### 9.1 Prompt and schema (exact text)
```python
SYSTEM_PROMPT = """You answer questions about two EU regulations, the GDPR and the EU AI Act, for a compliance team.

Use only the numbered sources in the user message. They are excerpts of the official legal text. Do not use outside knowledge, even if you know the answer.

Rules:
- End every factual sentence in the answer with one or more citation markers such as [2] or [1][3], pointing to the sources that support it.
- For each source you cite, add an entry to "citations" with the source number and a short quote (under 300 characters) copied word for word from that source.
- If the sources do not contain the answer, set "answerable" to false, leave "citations" empty, and use "answer" to say briefly what is missing. Do not guess.
- If the question is only partly covered, answer the covered part and say what is not covered.
- Write plain English for a business reader: 2 to 6 sentences, no preamble.
- Name provisions the way a lawyer would (for example "Article 17(1) GDPR") when that helps the reader."""

ANSWER_SCHEMA = {
  "type": "object",
  "additionalProperties": False,
  "required": ["answerable", "answer", "citations"],
  "properties": {
    "answerable": {"type": "boolean"},
    "answer": {"type": "string"},
    "citations": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["source", "quote"],
        "properties": {"source": {"type": "integer"}, "quote": {"type": "string"}},
      },
    },
  },
}

def build_user_prompt(question: str, hits: Sequence[Hit]) -> str
```
`build_user_prompt` output format (sources numbered from 1 in hit order):
```
<sources>
<source n="1" ref="GDPR Art. 17(1)" title="Right to erasure (‘right to be forgotten’)">
{chunk.text}
</source>
...
</sources>

Question: {question}
```
Recitals have `title=""` in the attribute.

### 9.2 Result models (pydantic)
```python
class SourceRef(BaseModel):  n: int; id: str; ref: str; title: str; url: str; score: float
class Citation(BaseModel):   n: int; ref: str; url: str; quote: str; quote_verified: bool
class Answer(BaseModel):
    question: str
    answerable: bool
    answer: str
    citations: list[Citation]
    sources: list[SourceRef]
    guardrail: str | None = None   # None | "no_sources" | "no_valid_citations"
    backend: str
    model: str
    retrieval_ms: int
    generation_ms: int
```

### 9.3 Guardrails
```python
def normalise_for_match(text: str) -> str
def quote_matches(quote: str, source_text: str) -> bool
def apply_guardrails(raw: dict, hits: Sequence[Hit]) -> tuple[bool, str, list[Citation], str | None]
    # returns (answerable, answer, citations, guardrail)
```
- `normalise_for_match`: map `‘ ’ ‚ ′` to `'`, `“ ” „ ″` to `"`, `– —` to `-`, ` ` to space, then casefold, then collapse whitespace and strip.
- `quote_matches`: split the quote on `...` and `…`. Every non-empty segment (after normalising) must be a substring of the normalised source text. A quote with no non-empty segment → `False`.
- Valid source numbers are `1..len(hits)`. Citations with any other number are dropped. In `answer`, markers `[n]` with an invalid `n` are removed (and a single space left behind before punctuation is tidied). Valid markers stay.
- Each kept citation becomes a `Citation` with `ref`/`url` from its hit and `quote_verified = quote_matches(quote, hit.chunk.text)`.
- If `raw["answerable"]` is true but no citation survived, return `answerable=False`, guardrail `"no_valid_citations"` and answer `"I couldn't find a grounded answer to this in the GDPR or AI Act text."` with no citations.
- If `raw["answerable"]` is false, citations are returned empty and the answer text is kept as given.

### 9.4 QAService
```python
class QAService:
    def __init__(self, retriever, llm: LLM, top_k: int = 8, mode: str = "hybrid_rerank"): ...
    def ask(self, question: str, regulation: str | None = None) -> Answer
```
- Strips the question. An empty question → `ValueError`.
- Retrieves `top_k` hits (`retriever.search(question, k=top_k, regulation=regulation, mode=mode)`) and times retrieval and generation separately in ms (`time.perf_counter`).
- No hits → returns an `Answer` with `answerable=False`, guardrail `"no_sources"`, answer `"No relevant provisions were found for this question."`, empty citations and sources, `generation_ms=0`, `model=""`. **The LLM is not called.**
- Otherwise it calls `llm.generate_json(SYSTEM_PROMPT, build_user_prompt(question, hits), ANSWER_SCHEMA)`, runs `apply_guardrails`, and fills `sources` (n, id, ref, title, url, score for every hit), `backend=llm.name` and `model=result.model`.
- `LLMError` propagates.

---

## 10. evals.py

Case formats (JSON lines):
- retrieval: `{"id": str, "question": str, "expected": [ref_base strings], "regulation": "GDPR" | "AI_ACT" | null}`
- answers: `{"id": str, "question": str, "expect_answerable": bool, "expected": [ref_base strings]}` (`expected` is empty for out-of-scope cases)

```python
def load_jsonl(path: Path) -> list[dict]          # skips blank lines
def hit_at_k(refs: Sequence[str], expected: Sequence[str], k: int) -> bool
    # True if any of the first k refs has ref_base in {ref_base(e) for e in expected}
def reciprocal_rank(refs: Sequence[str], expected: Sequence[str], k: int = 10) -> float
    # 1/position of the first relevant ref within the first k, else 0.0
def run_retrieval_eval(retriever, cases: Sequence[dict], modes: Sequence[str] = MODES,
                       ks: Sequence[int] = (1, 3, 5, 10)) -> dict
def run_answer_eval(service: QAService, cases: Sequence[dict], judge: LLM | None = None) -> dict
def format_retrieval_markdown(report: dict) -> str
def format_answer_markdown(report: dict) -> str
```
- `run_retrieval_eval` searches each case once per mode with `k=max(ks)`, passing the case's `regulation`. Report shape: `{"n": int, "modes": {mode: {"hit@1": float, "hit@3": …, "hit@5": …, "hit@10": …, "mrr@10": float}}, "misses": {mode: [case ids with no hit within max(ks)]}}`. Rates are fractions in [0, 1], rounded to 3 decimals. The MRR key is named after the depth actually searched, `f"mrr@{max(ks)}"`: it is `mrr@10` with the default `ks`, and `mrr@3` for `ks=(1, 3)`, because only 3 results were retrieved and calling that MRR@10 would mislabel it.
- `run_answer_eval` asks every question. Per case it records id, answerable, guardrail, cited ref_bases, quote_verified flags, latency (retrieval_ms + generation_ms), and the error message if `LLMError` was raised (it counts as a failure and the loop continues). Metrics (fractions rounded to 3 decimals, latency in ms):
  - `answer_rate`: share of `expect_answerable` cases answered (`answerable=True`).
  - `refusal_rate`: share of out-of-scope cases (`expect_answerable=False`) with `answerable=False`.
  - `citation_accuracy`: share of answered in-scope cases where at least one cited ref_base is in `expected`.
  - `quote_verified_rate`: verified citations / all citations, over all cases (`None` if there were no citations).
  - `latency_p50_ms`, `latency_p95_ms` (nearest-rank method).
  - `errors`: number of cases where `ask` raised. A judge that raises `LLMError` does not count here. That case keeps its answer metrics, its verdict is `None` with the judge error recorded on the case, and it counts as not `"supported"` for `faithfulness`.
  - If `judge` is given: `faithfulness`: share of answered cases the judge marks `"supported"`. The judge gets `JUDGE_SYSTEM_PROMPT` and a user prompt with the question, the answer, and the full text of each cited source. Schema: `{"verdict": "supported" | "partially_supported" | "unsupported", "reason": str}` (enum, `additionalProperties: false`). Store the verdict per case.
  - Report shape: `{"n": int, "metrics": {...}, "cases": [...]}`.
- `JUDGE_SYSTEM_PROMPT`: one short paragraph telling the judge to check, claim by claim, whether the answer is fully supported by the given source texts alone, and to reply only in the schema.
- The markdown formatters produce one GitHub table each (retrieval: one row per mode, with columns `hit@1 hit@3 hit@5 hit@10 MRR@10`, shown as percentages with one decimal, MRR with 3 decimals).

---

## 11. config.py and wiring.py

```python
@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://cqa:cqa@localhost:5433/cqa"
    data_dir: Path = Path("data")
    llm_backend: str = "auto"                 # auto | anthropic | claude-code
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "medium"
    claude_code_model: str = "opus"
    claude_bin: str = "claude"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"   # "" disables reranking
    model_cache_dir: str | None = None
    top_k: int = 8

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings": ...
```
Env names: `DATABASE_URL, DATA_DIR, LLM_BACKEND, ANTHROPIC_API_KEY, ANTHROPIC_MODEL, ANTHROPIC_EFFORT, CLAUDE_CODE_MODEL, CLAUDE_BIN, EMBED_MODEL, RERANK_MODEL, MODEL_CACHE_DIR, TOP_K`. `from_env(None)` first loads `.env` with python-dotenv (without overriding real environment variables), then reads `os.environ`. A passed `env` mapping is used as-is (for tests). Empty strings count as unset, except `RERANK_MODEL` where `""` explicitly disables reranking.

`wiring.py`: `build_embedder(s)`, `build_reranker(s)` (None when `rerank_model == ""`), `build_store(s, dim)`, `build_retriever(s)`, `build_service(s)`. These are thin constructors with no logic worth unit-testing beyond `build_reranker` returning `None`.

---

## 12. api.py, cli.py, UI

### 12.1 API
```python
def create_app(service_factory: Callable[[], QAService] | None = None) -> FastAPI
```
- The service is created lazily on the first request by `service_factory` (default: `build_service(Settings.from_env())`) and cached on `app.state`. Tests inject a fake.
- `POST /ask` body `{"question": str, "regulation": "GDPR" | "AI_ACT" | null}`. The question must be 3–500 characters after stripping, otherwise 422. An unknown regulation → 422. Returns the `Answer` JSON. `LLMError` → 502 `{"detail": "The language model failed: <message>"}`.
- `GET /search?q=…&k=8&regulation=…&mode=hybrid_rerank` → `{"hits": [{"id","ref","title","url","text","score","vector_rank","keyword_rank","rerank_score"}]}`. `k` is limited to 1–20, otherwise 422. An unknown mode → 422.
- `GET /health` → `{"status": "ok"}`. Does not create the service.
- `GET /` → the UI (`static/index.html`).

### 12.2 CLI (`cqa`, argparse)
`cqa download [--force]` · `cqa ingest [--reset]` (downloads missing files, parses every source, embeds in batches of 64 with progress on stderr, upserts, prints chunk counts per regulation) · `cqa search QUERY [-k 8] [--mode …] [--regulation …]` · `cqa ask QUESTION [--regulation …] [--json]` · `cqa eval retrieval [--cases evals/retrieval.jsonl] [--out evals/results]` · `cqa eval answers [--cases evals/answers.jsonl] [--judge] [--out evals/results]` · `cqa serve [--host 127.0.0.1] [--port 8000]`.
The eval commands write `<out>/retrieval.json` + `retrieval.md` (or `answers.json` + `answers.md`) and print the markdown table. `main(argv: list[str] | None = None) -> int` returns the exit code.

### 12.3 UI (`src/compliance_qa/static/index.html`)
One self-contained page in vanilla HTML/CSS/JS with no build step and no external CDN.
- Header "Compliance Q&A" with the subtitle "GDPR and EU AI Act, answered with citations".
- A question box, a regulation selector (All / GDPR / AI Act), an Ask button (Enter submits), and 3 example questions as clickable chips.
- The answer card turns `[n]` markers into small links that jump to source `n` in the list below. Each listed source shows its ref, title, a "Read on EUR-Lex" link (`target="_blank" rel="noopener"`) and the quote with a ✓ "verified quote" or ⚠ "quote not found in source" badge.
- An unanswerable result shows a neutral notice instead of an answer.
- It shows a loading state, an error message on non-200, and a footer: "Answers are generated from the official text and may be incomplete. Not legal advice."
- **Security:** all model and source text is inserted with `textContent` / created DOM nodes, never `innerHTML` with untrusted strings.
- Clean and responsive (max-width ~760 px), system font stack, accessible labels and focus styles.

---

## 13. Tests

- Default run (`pytest`) = unit tests only: fixtures, fakes and mocks, no network, no Postgres, no model downloads, under ~10 s.
- `@pytest.mark.integration`: needs Postgres + pgvector at `TEST_DATABASE_URL` (default `postgresql://cqa:cqa@localhost:5433/cqa`). Uses a unique table name per test session (e.g. `test_chunks_<random hex>`) that is dropped afterwards, plus small fake embeddings (e.g. dim 8). Skipped (not failed) if the database is unreachable.
- `@pytest.mark.slow`: real fastembed models and/or the full `data/raw` files. Skipped if the files are missing.
- Fakes: a fake store/embedder/reranker for the retriever, a fake retriever + fake LLM for `QAService`, a fake Anthropic client (records kwargs, returns `SimpleNamespace` responses) and a fake runner for `ClaudeCodeLLM`, and a fake service for the API (`fastapi.testclient.TestClient`).

## 14. Supporting files (implementer)
- `docker-compose.yml`: service `db`, image `pgvector/pgvector:pg17`, user/password/db `cqa`, port `5433:5432`, named volume, `pg_isready` healthcheck.
- `Makefile` (with a `CONTAINER ?= $(shell command -v docker || command -v podman)` fallback so it works with Docker or Podman): `install`, `db-up` (runs the container directly with `$(CONTAINER) run`, idempotent), `db-down`, `ingest`, `test`, `test-all` (`-m ""`, needs the db), `lint`, `eval`, `serve`.
- `.env.example` with every variable from §11 and comments. `ANTHROPIC_API_KEY=` is left empty.
- `.github/workflows/ci.yml`: on push/PR, Python 3.12, `pip install -e ".[dev]"`, `ruff check .`, `pytest`, then a second job with a `pgvector/pgvector:pg17` service container running `pytest -m integration`.
- `README.md`: written last, by the main session, from real eval output only.

---

## 15. Query rewriting and multi-query retrieval (added after the first eval)

**Why:** the first retrieval eval showed most misses are vocabulary gaps. Users say "fix my wrong address" or "screens CVs", while the law says "rectification" or "recruitment or selection of natural persons". The fix is to let Claude rewrite the question into the regulation's own wording, search with every version, and fuse the results (multi-query retrieval / RAG-Fusion).

### 15.1 rewrite.py
```python
REWRITE_SYSTEM_PROMPT = """You help search the text of two EU regulations, the GDPR and the EU AI Act.

Rewrite the user's question into 1 to 3 short search queries that use the vocabulary of the legal text itself, for example "data subject", "controller", "processor", "erasure", "supervisory authority", "high-risk AI system", "provider", "deployer". Each query is a phrase of 3 to 12 words, not a full sentence. If the question has more than one angle, cover each angle with its own query. Do not answer the question, and do not name article numbers unless the user did."""

REWRITE_SCHEMA = {
  "type": "object",
  "additionalProperties": False,
  "required": ["queries"],
  "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
}

class QueryRewriter:
    def __init__(self, llm: LLM, max_queries: int = 3): ...
    def rewrite(self, question: str) -> list[str]
```
- One call: `llm.generate_json(REWRITE_SYSTEM_PROMPT, question, REWRITE_SCHEMA)`.
- Cleaning, in order: keep only string items; strip them; drop empty ones; drop items equal to the question (case-insensitive, after stripping both); remove case-insensitive duplicates, keeping the first; keep at most `max_queries`.
- On `LLMError`: log a warning and return `[]`. Rewriting is an optional boost, and retrieval must still work with the original question alone. Other exceptions propagate.
- Missing or non-list `queries` → `[]`.

### 15.2 retrieve.py changes
- `MODES = ("vector", "keyword", "hybrid", "hybrid_rerank", "multi_query_rerank")`.
- `HybridRetriever.__init__` gains a keyword argument `rewriter: QueryRewriter | None = None` (after `rrf_k`). Existing positional order is unchanged.
- `multi_query_rerank`:
  1. `queries = [q] + rewriter.rewrite(q)` (only `[q]` if there is no rewriter). The rewriter is called **once** per search.
  2. For **each** query, get a vector list (`embedder.embed_query(query)` → `store.vector_search(…, candidates, regulation)`) and a keyword list (`store.keyword_search(query, candidates, regulation)`).
  3. Fuse **all** these id lists in one `rrf_fuse` call, in the order original-vector, original-keyword, then each rewrite's vector and keyword lists in rewrite order. Keep the first `candidates` fused ids.
  4. `vector_rank` and `keyword_rank` on each hit refer to the **original** question's lists (`None` if absent there).
  5. Rerank exactly as in `hybrid_rerank`, always scoring against the **original** question, never a rewrite. Without a reranker, `score` = RRF score.
  - If there is no rewriter, or the rewriter returns `[]`, the result is identical to `hybrid_rerank`.
- The hybrid and multi-query paths share one fusion helper. There must be no duplicated fusion or rerank logic.
- The other modes never call the rewriter.

### 15.3 Settings and wiring
- `Settings.retrieval_mode: str = "hybrid_rerank"` (env `RETRIEVAL_MODE`, empty = default). `QAService` is built with `mode=settings.retrieval_mode`. An unknown mode makes `build_service` raise `ValueError` before anything is built.
- `build_retriever(s)` always attaches a `QueryRewriter(make_llm(s))`. Constructing an LLM makes no network or CLI call; only `multi_query_rerank` uses it.
- `.env.example` documents `RETRIEVAL_MODE` (`hybrid_rerank` or `multi_query_rerank`, explaining that the second costs one extra LLM call per question).
- `QAService` logs the rewritten queries at INFO when the mode is `multi_query_rerank`. To do that without coupling, `HybridRetriever` keeps the queries used by its last `multi_query_rerank` search in an attribute `last_queries: list[str]` (the original plus rewrites; `[]` before any multi-query search).

### 15.4 Evals and CLI
- `run_retrieval_eval` defaults to all five modes. `cqa eval retrieval` gains `--modes` (comma-separated, validated against `MODES`) and keeps `--cases` / `--out`. The output file names stay `retrieval.json` / `retrieval.md`, with the stem taken from the cases file when it is not `retrieval.jsonl`: `--cases evals/retrieval_holdout.jsonl` writes `retrieval_holdout.json` / `retrieval_holdout.md`. `cqa eval answers` follows the same naming rule (`--cases evals/answers_holdout.jsonl` writes `answers_holdout.json` / `.md`).
- `cqa search --mode multi_query_rerank` works.

## 16. UI fixes (added after review)
- Citation markers never start a line. A line must never begin with a marker, or with the punctuation that directly follows one: the word before a marker group, the markers and any directly following punctuation stay together (e.g. a `white-space: nowrap` wrapper).
- Example chips: text left-aligned, `border-radius` ≤ 16px, so a chip that wraps to two lines reads as a rounded rectangle, not an oval.
- `<link rel="icon" href="data:,">` in `<head>` so browsers don't request `/favicon.ico` and get 404.

## 17. Hardening (added after the second review)
- **Rewriter timeout.** Rewriting is an optional boost, so it must not hold a question for minutes. `Settings.rewrite_timeout_s: float = 30.0` (env `REWRITE_TIMEOUT_S`; empty = default). `make_llm(settings, timeout_s: float | None = None)`: when `timeout_s` is given, `ClaudeCodeLLM` gets `timeout_s=timeout_s` and `AnthropicLLM` gets `timeout_s=timeout_s`. `AnthropicLLM.__init__` gains `timeout_s: float | None = None` (last argument); when set, it is sent as the per-request `timeout=` keyword on `messages.create`, and when `None` no `timeout` keyword is sent. `build_retriever` builds the rewriter with `QueryRewriter(make_llm(s, timeout_s=s.rewrite_timeout_s))`. A timeout is an `LLMError`, so the rewriter falls back to the original question (§15.1).
- **`cqa serve` fails fast** on an unknown `RETRIEVAL_MODE`: it prints an error to stderr and returns exit code 2 without calling `uvicorn.run`.
- **`QueryRewriter(max_queries <= 0)`** raises `ValueError`.
- **Logging:** in `multi_query_rerank` mode, `QAService` logs only the rewritten queries (`last_queries[1:]`) at INFO, never the original question text.
- **UI example chips** (exact text, in this order): "Can a customer make us delete their data?", "We use AI to screen job applications. Is that high-risk?", "How quickly must we report a data breach to the regulator?".
- **`.env.example`** documents `REWRITE_TIMEOUT_S`, and sets `RETRIEVAL_MODE=multi_query_rerank` as the recommended value, because it scored best on both eval sets. It keeps the comment that this mode costs one extra LLM call per question. The code default stays `hybrid_rerank`, which is cheaper and makes no extra call.
