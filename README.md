# Compliance Q&A

Ask a plain-English question about the **GDPR** or the **EU AI Act** and get a short answer in which every claim cites the exact article, with a link to the official text on EUR-Lex.

![Compliance Q&A answering "We use AI to screen job applications. Is that high-risk?"](docs/screenshot.png)

## Why

Compliance, legal and product teams spend hours looking up what these two regulations actually say. Typical questions are "Can a customer make us delete their data?", "How fast must we report a breach?" and "Is our CV-screening tool high-risk?". This tool answers in seconds, and every sentence points to the provision it comes from, so a person can check it in one click. If the answer isn't in the law, it says so instead of guessing.

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        A[EU Publications Office<br/>Cellar API] --> B[XHTML parser<br/>article / paragraph chunks]
        B --> C[bge-small embeddings<br/>local, fastembed]
        C --> D[(Postgres + pgvector<br/>+ full-text index)]
    end
    subgraph Ask
        Q[Question] --> R[Claude rewrites it<br/>into legal wording]
        R --> S[Vector + keyword search<br/>for every query]
        D --> S
        S --> F[Reciprocal Rank Fusion]
        F --> X[Cross-encoder rerank<br/>top 8]
        X --> G[Claude answers with<br/>JSON-schema output]
        G --> V[Citation guardrails<br/>quotes checked word for word]
        V --> U[API + web UI]
    end
```

1. **Ingest.** The script downloads the official XHTML of both regulations from the EU Publications Office's Cellar API. It splits them along the law's own structure: one chunk per numbered paragraph, recital or annex, with long ones split at point boundaries and the paragraph's opening line repeated on each part. It then embeds them locally and stores them in Postgres with pgvector and a full-text index. Result: 1,344 chunks (GDPR 579, AI Act 765).
2. **Retrieve.** Claude rewrites the question into the regulation's vocabulary ("screen CVs" becomes "recruitment or selection of natural persons"). Each version runs as a vector search and a keyword search, and Reciprocal Rank Fusion merges all the lists. A cross-encoder reranks the merged candidates against the original question.
3. **Answer.** Claude gets the top 8 provisions as numbered sources and must return JSON matching a schema: `answerable`, `answer` with `[n]` markers, and `citations` with word-for-word quotes. It is told to use only the sources and to say when they don't contain the answer.
4. **Check.** Before anything is shown, the code drops citations to sources that weren't provided and removes broken `[n]` markers. It also checks that every quote really appears in its source. An "answer" that ends up with no valid citation is turned into an honest "couldn't find a grounded answer".

## Design decisions

| Decision | Why |
|---|---|
| Chunk by article and paragraph, not by fixed size | Legal text has natural units. Citations like "Art. 17(1)" map one-to-one to chunks. |
| Hybrid search (pgvector + Postgres full-text) fused with RRF | Vectors catch meaning, keywords catch exact legal terms. RRF merges ranked lists without tuning weights. |
| Length-normalised keyword ranking (`ts_rank_cd(…, 2)`) | Measured during development on the 55 questions: plain ranking favoured long chunks. Fixing it took keyword hit@10 from 20.0% to 63.6% and hybrid from 74.5% to 87.3%. |
| Cross-encoder reranking | The largest single gain on held-out questions: hybrid top-10 went from 64% to 88%. |
| Query rewriting (multi-query retrieval) | Users and the law use different words. Rewriting raised development-set top-5 from 81.8% to 90.9%. |
| Structured output with a JSON schema | Answers and citations come back as data the code can verify, not free text to parse. |
| Quote verification and refusal guardrails | A citation that isn't in the source is visible (⚠). A question outside the two laws is declined. |
| Swappable LLM backend | The production backend calls the Claude API (Opus 5.5, with prompt caching and the server-side refusal fallback turned on). Locally it runs through the Claude Code CLI, so no API key is needed for development. |
| Retrieval runs locally | Embedding and reranking models are small ONNX models: no GPU, no per-query cost, and the data stays on the machine. |

## Results

All numbers come from `cqa eval` runs on this code. Raw output is in [`evals/results/`](evals/results/).

### Retrieval: development set (55 questions)

The share of questions where the right article is in the top *k* results. These questions were also used while building the system, so they may flatter it. See the held-out set below.

| Mode | top-1 | top-3 | top-5 | top-10 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| vector | 38.2% | 65.5% | 78.2% | 83.6% | 0.552 |
| keyword | 30.9% | 47.3% | 52.7% | 63.6% | 0.405 |
| hybrid (RRF) | 45.5% | 60.0% | 69.1% | 87.3% | 0.567 |
| hybrid + rerank | 49.1% | 78.2% | 81.8% | 89.1% | 0.639 |
| **+ query rewriting** | **52.7%** | **83.6%** | **90.9%** | **96.4%** | **0.687** |

### Retrieval: held-out set (25 questions)

These were written and checked against the law **before** query rewriting was built, and nothing was tuned on them.

| Mode | top-1 | top-3 | top-5 | top-10 | MRR@10 |
| --- | --- | --- | --- | --- | --- |
| vector | 28.0% | 48.0% | 60.0% | 72.0% | 0.417 |
| keyword | 8.0% | 20.0% | 28.0% | 40.0% | 0.159 |
| hybrid (RRF) | 28.0% | 40.0% | 52.0% | 64.0% | 0.375 |
| hybrid + rerank | 28.0% | 64.0% | 72.0% | 88.0% | 0.498 |
| **+ query rewriting** | **32.0%** | **68.0%** | **76.0%** | **88.0%** | **0.528** |

What this shows:
- Reranking is what makes hybrid search pay off.
- Held-out scores are lower than development scores, as expected.
- With 25 questions, one question is 4 points, so the gain from rewriting here is a positive sign, not proof.

### Answers (15 questions: 10 in scope, 5 deliberately off-topic)

Claude Opus 5.5 answers, and a second Claude call grades each answer against its cited sources (LLM-as-judge).

| Metric | hybrid + rerank | + query rewriting |
| --- | --- | --- |
| Off-topic questions correctly declined (Irish tax, HIPAA, CCPA, …) | 100% | 100% |
| Quotes found word for word in the cited source | 100% | 100% |
| Answers fully supported by their sources (judge) | 88.9% | 88.9% |
| In-scope questions answered | 90.0% | 90.0% |
| Answers citing the expected provision | 77.8% | **88.9%** |
| Median latency (local Claude Code CLI) | 7.4 s | 14.5 s |

Query rewriting buys better citations with an extra model call. It is the recommended setting in `.env.example`; the code default is the faster `hybrid_rerank`.

## Quick start

Requirements: Python 3.11+, Docker or Podman, and either the [Claude Code](https://claude.com/claude-code) CLI (local) or an Anthropic API key.

```bash
make install                  # virtualenv + package + dev tools
cp .env.example .env          # set ANTHROPIC_API_KEY, or leave it empty to use Claude Code locally
make db-up                    # Postgres + pgvector on localhost:5433
.venv/bin/cqa ingest          # download, parse, embed and store both laws (~2 min)

.venv/bin/cqa ask "How quickly must we report a data breach to the regulator?"
make serve                    # web UI and API on http://127.0.0.1:8000
```

Other commands:

```bash
.venv/bin/cqa search "right to be forgotten" --mode hybrid_rerank   # see the raw retrieval
.venv/bin/cqa eval retrieval                                         # retrieval metrics, all modes
.venv/bin/cqa eval retrieval --cases evals/retrieval_holdout.jsonl   # held-out set
.venv/bin/cqa eval answers --judge                                   # answer metrics with the LLM judge
```

### API

| Endpoint | Purpose |
|---|---|
| `POST /ask` `{"question": "...", "regulation": "GDPR" \| "AI_ACT" \| null}` | Answer with citations, sources and timings |
| `GET /search?q=...&k=8&mode=...` | Raw retrieval results with vector, keyword and rerank scores |
| `GET /health` | Liveness |

## Testing

476 automated tests, written from a behaviour spec ([`docs/SPEC.md`](docs/SPEC.md)) separately from the implementation:

```bash
make test        # 451 unit tests: no network, database or models (~4 s)
make test-all    # adds 20 integration tests (real Postgres + pgvector) and 5 slow tests (real models, full documents)
make lint
```

The unit tests use fakes for the database, models and LLM. They cover the parser on real EUR-Lex excerpts, the fusion maths, the guardrails, both LLM backends (exact request shapes and every error path), the API, the CLI and the UI's safety rules (all untrusted text goes through `textContent`, links only to EUR-Lex). GitHub Actions runs lint, the unit tests and the integration tests against a pgvector service container.

## Project layout

```
src/compliance_qa/
  sources.py   download from the EU Cellar API
  parse.py     XHTML → article / paragraph / recital / annex chunks
  embed.py     local embeddings (bge-small-en-v1.5)
  rerank.py    cross-encoder reranker (ms-marco-MiniLM-L-6-v2)
  store.py     Postgres: pgvector HNSW index + full-text search
  rewrite.py   query rewriting with Claude
  retrieve.py  vector / keyword / hybrid / rerank / multi-query modes, RRF
  llm.py       Claude API backend + Claude Code CLI backend
  answer.py    prompt, JSON schema, citation guardrails, QAService
  evals.py     retrieval and answer metrics, LLM judge
  api.py       FastAPI app
  cli.py       `cqa` command
  static/      single-page UI (no build step)
evals/         golden questions (development and held-out) and results
tests/         unit, integration and slow tests
```

## How this was built

Built with AI coding agents (Claude Code), spec-first and test-first, with each role kept separate:

1. **Spec first.** [`docs/SPEC.md`](docs/SPEC.md) defined every interface, rule and edge case before any code existed.
2. **Tests from the spec.** One agent wrote the tests from the spec alone. It then proved them: it broke a throwaway implementation on purpose and checked that every break was caught.
3. **Code to pass them.** A different agent wrote the implementation and was not allowed to edit the tests.
4. **Independent review.** A third agent reviewed and attacked the result. It found:
   - a database connection that was never reopened after a drop;
   - an OS error that escaped as a crash instead of a clean error;
   - UI links that weren't restricted to EUR-Lex;
   - per-request logging that could mix up concurrent requests.
   All were fixed and pinned with new tests.
5. **Measured, not claimed.** Each improvement started as a measured problem in the evals: the length-biased keyword ranking, then the vocabulary gap that query rewriting fixed. Every number in this README comes from an eval run.

Keeping the test writer, the implementer and the reviewer separate means the tests don't just mirror the code. Every claim is also checked by someone who didn't write it.

## Limitations and next steps

- **Coverage:** two regulations, English only, no national laws, guidance or case law.
- **Retrieval misses** still happen. For example, "Do we need a data protection officer?" didn't retrieve Art. 37(1), and the system said so instead of answering. Next steps: rerank against the rewrites as well as the original question, and try a larger reranker.
- **Small eval sets** (55 + 25 retrieval, 15 answer questions), and the judge is from the same model family as the answerer. A human-labelled set would be the next step.
- **Latency:** about 7 to 15 s per question through the local Claude Code CLI (not yet measured on the API backend). On the API backend, the SDK may retry a slow rewrite before the system falls back to the original question.
- **Not production-hardened:** no authentication or rate limiting. Run it on localhost.

## Data and disclaimer

The legal texts come from the EU Publications Office (© European Union, https://eur-lex.europa.eu), and reuse is authorised under Commission Decision 2011/833/EU. Answers are generated from the official text and may be incomplete. **Not legal advice.**
