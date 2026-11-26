"""The `cqa` command line: download, ingest, search, ask, eval, serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from compliance_qa.answer import Answer
from compliance_qa.api import create_app
from compliance_qa.config import Settings
from compliance_qa.embed import Embedder
from compliance_qa.evals import (
    format_answer_markdown,
    format_retrieval_markdown,
    load_jsonl,
    run_answer_eval,
    run_retrieval_eval,
)
from compliance_qa.llm import LLMError, make_llm
from compliance_qa.models import Chunk
from compliance_qa.parse import parse_regulation
from compliance_qa.retrieve import MODES, validate_mode
from compliance_qa.sources import SOURCES, download
from compliance_qa.store import PgStore
from compliance_qa.wiring import build_embedder, build_retriever, build_service, build_store

EMBED_BATCH_SIZE = 64
SNIPPET_CHARS = 160
REGULATION_KEYS = [source.key for source in SOURCES]


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("compliance_qa").setLevel(logging.INFO)
    return args.handler(Settings.from_env(), args)


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------


def _download(settings: Settings, args: argparse.Namespace) -> int:
    for source in SOURCES:
        print(download(source, settings.data_dir, force=args.force))
    return 0


def _ingest(settings: Settings, args: argparse.Namespace) -> int:
    paths = {source.key: download(source, settings.data_dir) for source in SOURCES}
    embedder = build_embedder(settings)
    store = build_store(settings, embedder.dim)
    try:
        if args.reset:
            store.reset()
        else:
            store.init_schema()
        counts = {}
        for source in SOURCES:
            chunks = parse_regulation(paths[source.key].read_bytes(), source)
            _embed_and_upsert(chunks, embedder, store, label=source.key)
            counts[source.key] = len(chunks)
    finally:
        store.close()
    for key, count in counts.items():
        print(f"{key}: {count} chunks")
    return 0


def _embed_and_upsert(
    chunks: Sequence[Chunk], embedder: Embedder, store: PgStore, label: str
) -> None:
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[start : start + EMBED_BATCH_SIZE]
        store.upsert(batch, embedder.embed_documents([c.search_text for c in batch]))
        print(f"\r{label}: embedded {start + len(batch)}/{len(chunks)}", end="", file=sys.stderr)
    print(file=sys.stderr)


def _search(settings: Settings, args: argparse.Namespace) -> int:
    retriever = build_retriever(settings)
    hits = retriever.search(args.query, k=args.k, regulation=args.regulation, mode=args.mode)
    if args.mode == "multi_query_rerank":
        print("Queries: " + " | ".join(getattr(retriever, "last_queries", [])))
    if not hits:
        print("No results.")
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        text = chunk.text.replace("\n", " ")
        snippet = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "…"
        print(f"{rank:>2}. {chunk.ref}  (score {hit.score:.4f})  {chunk.title}")
        print(f"    {snippet}")
        print(f"    {chunk.url}")
    return 0


def _ask(settings: Settings, args: argparse.Namespace) -> int:
    try:
        answer = build_service(settings).ask(args.question, regulation=args.regulation)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LLMError as exc:
        print(f"The language model failed: {exc}", file=sys.stderr)
        return 1
    print(answer.model_dump_json(indent=2) if args.json else _format_answer(answer))
    return 0


def _format_answer(answer: Answer) -> str:
    lines = [answer.answer if answer.answerable else f"Not answerable: {answer.answer}"]
    if answer.citations:
        lines += ["", "Citations:"]
        for c in answer.citations:
            badge = "verified quote" if c.quote_verified else "QUOTE NOT FOUND IN SOURCE"
            lines += [f"  [{c.n}] {c.ref} ({badge})", f"      “{c.quote}”", f"      {c.url}"]
    if answer.sources:
        lines += ["", "Sources: " + ", ".join(f"[{s.n}] {s.ref}" for s in answer.sources)]
    lines += [
        "",
        f"backend={answer.backend} model={answer.model or '-'} guardrail={answer.guardrail} "
        f"retrieval_ms={answer.retrieval_ms} generation_ms={answer.generation_ms}",
    ]
    return "\n".join(lines)


def _eval_retrieval(settings: Settings, args: argparse.Namespace) -> int:
    cases = load_jsonl(args.cases)
    report = run_retrieval_eval(build_retriever(settings), cases, modes=args.modes)
    _write_report(args.out, args.cases.stem, report, format_retrieval_markdown(report))
    return 0


def _eval_answers(settings: Settings, args: argparse.Namespace) -> int:
    judge = make_llm(settings) if args.judge else None
    report = run_answer_eval(build_service(settings), load_jsonl(args.cases), judge=judge)
    _write_report(args.out, args.cases.stem, report, format_answer_markdown(report))
    return 0


def _write_report(out_dir: Path, name: str, report: dict, markdown: str) -> None:
    """Write `<name>.json` and `<name>.md` (name = the cases file's stem) and print the table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / f"{name}.md").write_text(markdown, encoding="utf-8")
    print(markdown)


def _serve(settings: Settings, args: argparse.Namespace) -> int:
    # The service is built on the first request, so check the mode now rather than then.
    try:
        validate_mode(settings.retrieval_mode)
    except ValueError as exc:
        print(f"Error: RETRIEVAL_MODE: {exc}", file=sys.stderr)
        return 2
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


# --------------------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------------------


def _modes(value: str) -> tuple[str, ...]:
    """Parse a comma-separated list of search modes (duplicates are dropped, order kept)."""
    modes = tuple(dict.fromkeys(mode.strip() for mode in value.split(",") if mode.strip()))
    unknown = [mode for mode in modes if mode not in MODES]
    if not modes or unknown:
        raise argparse.ArgumentTypeError(
            f"unknown mode(s) {', '.join(unknown) or value!r}; choose from {', '.join(MODES)}"
        )
    return modes


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cqa", description="Question answering over the GDPR and the EU AI Act."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download_cmd = commands.add_parser("download", help="download the official texts")
    download_cmd.add_argument("--force", action="store_true", help="download even if present")
    download_cmd.set_defaults(handler=_download)

    ingest = commands.add_parser("ingest", help="parse, embed and store both regulations")
    ingest.add_argument("--reset", action="store_true", help="drop and recreate the table first")
    ingest.set_defaults(handler=_ingest)

    search = commands.add_parser("search", help="show the retrieved provisions for a query")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=8, help="number of results (default 8)")
    search.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    search.add_argument("--regulation", choices=REGULATION_KEYS)
    search.set_defaults(handler=_search)

    ask = commands.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("--regulation", choices=REGULATION_KEYS)
    ask.add_argument("--json", action="store_true", help="print the full answer as JSON")
    ask.set_defaults(handler=_ask)

    evals = commands.add_parser("eval", help="run an evaluation").add_subparsers(
        dest="suite", required=True
    )
    retrieval = evals.add_parser("retrieval", help="hit@k and MRR for each search mode")
    retrieval.add_argument("--cases", type=Path, default=Path("evals/retrieval.jsonl"))
    retrieval.add_argument(
        "--modes", type=_modes, default=MODES, help="comma-separated modes (default: all)"
    )
    retrieval.add_argument("--out", type=Path, default=Path("evals/results"))
    retrieval.set_defaults(handler=_eval_retrieval)
    answers = evals.add_parser("answers", help="answer, refusal, citation and latency metrics")
    answers.add_argument("--cases", type=Path, default=Path("evals/answers.jsonl"))
    answers.add_argument("--judge", action="store_true", help="also grade faithfulness with Claude")
    answers.add_argument("--out", type=Path, default=Path("evals/results"))
    answers.set_defaults(handler=_eval_answers)

    serve = commands.add_parser("serve", help="run the API and web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=_serve)
    return parser
