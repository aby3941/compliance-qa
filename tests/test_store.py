"""§6 store.py: to_or_tsquery (unit), PgStore table validation (unit) and PgStore on a real
Postgres + pgvector (integration, skipped when the database is unreachable)."""

from __future__ import annotations

import dataclasses
import math
import random
import secrets
import time

import pytest

from compliance_qa.models import Chunk
from compliance_qa.store import PgStore, to_or_tsquery

UNREACHABLE_DSN = "postgresql://nobody:nothing@127.0.0.1:1/nodb?connect_timeout=1"


# --------------------------------------------------------------------------------------
# to_or_tsquery
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Right to be forgotten?", "right | to | be | forgotten"),
        ("erasure", "erasure"),
        ("Data data DATA processing data", "data | processing"),
        ("Art. 17(1) GDPR", "art | 17 | 1 | gdpr"),
        ("a & b | !c <-> d:*", "a | b | c | d"),
        ("high-risk AI_system", "high | risk | ai | system"),
        ("naïve café", "na | ve | caf"),
        ("  multiple   spaces\tand\nnewlines  ", "multiple | spaces | and | newlines"),
    ],
)
def test_to_or_tsquery(query, expected):
    assert to_or_tsquery(query) == expected


@pytest.mark.parametrize("query", ["", "   ", "?!", "—…‘’", "&|!():*<->"])
def test_to_or_tsquery_without_tokens_returns_none(query):
    assert to_or_tsquery(query) is None


def test_to_or_tsquery_neutralises_injection_looking_input():
    out = to_or_tsquery("'); DROP TABLE x; --")
    assert out == "drop | table | x"
    for token in out.split(" | "):
        assert token.isalnum() and token.isascii() and token == token.lower()


# --------------------------------------------------------------------------------------
# PgStore table-name validation (no database needed: must fail before connecting)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "table",
    [
        "Chunks",
        "1chunks",
        "chunk-s",
        "chunks; DROP TABLE users",
        'chunks"',
        "public.chunks",
        "",
        "a" * 64,
        "chünks",
    ],
)
def test_pgstore_rejects_invalid_table_names(table):
    with pytest.raises(ValueError):
        PgStore(UNREACHABLE_DSN, dim=8, table=table)


# --------------------------------------------------------------------------------------
# integration
# --------------------------------------------------------------------------------------

DIM = 8


def unit(i: int) -> list[float]:
    return [1.0 if j == i else 0.0 for j in range(DIM)]


def normalised(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    return [x / n for x in vec]


def chunk(id: str, regulation: str, kind: str, ref: str, title: str, text: str) -> Chunk:
    celex = "32016R0679" if regulation == "GDPR" else "32024R1689"
    anchor = id.split(":")[1]
    return Chunk(
        id=id,
        regulation=regulation,
        kind=kind,
        ref=ref,
        title=title,
        text=text,
        url=f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}#{anchor}",
    )


ERASURE = chunk(
    "GDPR:art_17:p1",
    "GDPR",
    "article",
    "GDPR Art. 17(1)",
    "Right to erasure (‘right to be forgotten’)",
    "1. The data subject shall have the right to obtain from the controller the erasure of "
    "personal data concerning him or her without undue delay.",
)
RECITAL = chunk(
    "GDPR:rct_65",
    "GDPR",
    "recital",
    "GDPR Recital 65",
    "",
    "A data subject should have the right to have personal data concerning him or her rectified.",
)
AI_PRACTICES = chunk(
    "AI_ACT:art_5:p1:part1",
    "AI_ACT",
    "article",
    "AI Act Art. 5(1)",
    "Prohibited AI practices",
    "1. The following AI practices shall be prohibited:\n(a) the placing on the market of "
    "manipulative systems.",
)
ALL = [ERASURE, RECITAL, AI_PRACTICES]
EMBEDDINGS = [unit(0), normalised([1.0, 1.0] + [0.0] * (DIM - 2)), unit(1)]


@pytest.fixture
def store(pg_dsn, pg_table):
    s = PgStore(pg_dsn, dim=DIM, table=pg_table)
    s.init_schema()
    yield s
    s.close()


@pytest.fixture
def filled(store):
    assert store.upsert(ALL, EMBEDDINGS) == 3
    return store


def _fetch(pg_dsn, query, params=()):
    import psycopg

    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        return conn.execute(query, params).fetchall()


@pytest.mark.integration
def test_init_schema_is_idempotent_and_starts_empty(store):
    store.init_schema()
    store.init_schema()
    assert store.count() == 0
    assert store.count("GDPR") == 0


@pytest.mark.integration
def test_schema_columns_and_indexes(store, pg_dsn, pg_table):
    cols = {
        name: (dtype, nullable, generated)
        for name, dtype, nullable, generated in _fetch(
            pg_dsn,
            "SELECT a.attname, format_type(a.atttypid, a.atttypmod), NOT a.attnotnull, "
            "a.attgenerated FROM pg_attribute a WHERE a.attrelid = %s::regclass "
            "AND a.attnum > 0 AND NOT a.attisdropped",
            (pg_table,),
        )
    }
    assert set(cols) == {
        "id",
        "regulation",
        "kind",
        "ref",
        "title",
        "text",
        "url",
        "embedding",
        "tsv",
    }
    for name in ("id", "regulation", "kind", "ref", "title", "text", "url"):
        assert cols[name][0] == "text", name
        assert cols[name][1] is False, f"{name} must be NOT NULL"
    assert cols["embedding"][0] == f"vector({DIM})"
    assert cols["embedding"][1] is False
    assert cols["tsv"][0] == "tsvector"
    assert cols["tsv"][2] == "s", "tsv must be GENERATED ALWAYS ... STORED"

    pk = _fetch(
        pg_dsn,
        "SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid = i.indrelid "
        "AND a.attnum = ANY(i.indkey) WHERE i.indrelid = %s::regclass AND i.indisprimary",
        (pg_table,),
    )
    assert [r[0] for r in pk] == ["id"]

    defs = [
        r[0]
        for r in _fetch(pg_dsn, "SELECT indexdef FROM pg_indexes WHERE tablename = %s", (pg_table,))
    ]
    assert any("USING hnsw (embedding vector_cosine_ops)" in d for d in defs), defs
    assert any("USING gin (tsv)" in d for d in defs), defs
    assert any("USING btree (regulation)" in d for d in defs), defs

    assert _fetch(pg_dsn, "SELECT 1 FROM pg_extension WHERE extname = 'vector'") == [(1,)]


@pytest.mark.integration
def test_upsert_returns_rows_written_and_count_filters(filled):
    assert filled.count() == 3
    assert filled.count("GDPR") == 2
    assert filled.count("AI_ACT") == 1
    assert filled.count("NOPE") == 0


@pytest.mark.integration
def test_upsert_updates_existing_ids(filled):
    changed = dataclasses.replace(
        ERASURE, text="Updated erasure text about zebras.", title="New title"
    )
    assert filled.upsert([changed], [unit(2)]) == 1
    assert filled.count() == 3
    top = filled.vector_search(unit(2), 1)
    assert top[0][0] == changed
    assert top[0][1] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.integration
def test_upsert_length_mismatch_raises(store):
    with pytest.raises(ValueError):
        store.upsert(ALL, EMBEDDINGS[:2])


@pytest.mark.integration
def test_upsert_wrong_dimension_raises(store):
    with pytest.raises(ValueError):
        store.upsert([ERASURE], [[1.0] * (DIM - 1)])
    with pytest.raises(ValueError):
        store.upsert([ERASURE, RECITAL], [unit(0), [0.5] * (DIM + 1)])


@pytest.mark.integration
def test_vector_search_orders_by_cosine_similarity_and_round_trips_chunks(filled):
    results = filled.vector_search(unit(0), 10)
    assert [c for c, _ in results] == [ERASURE, RECITAL, AI_PRACTICES]
    scores = [s for _, s in results]
    assert scores == pytest.approx([1.0, 1 / math.sqrt(2), 0.0], abs=1e-4)


@pytest.mark.integration
def test_vector_search_k_and_regulation_filter(filled):
    assert [c.id for c, _ in filled.vector_search(unit(0), 1)] == [ERASURE.id]
    assert [c.id for c, _ in filled.vector_search(unit(0), 10, regulation="GDPR")] == [
        ERASURE.id,
        RECITAL.id,
    ]
    assert [c.id for c, _ in filled.vector_search(unit(0), 10, regulation="AI_ACT")] == [
        AI_PRACTICES.id
    ]


@pytest.mark.integration
def test_keyword_search_matches_text_title_and_scores_positive(filled):
    res = filled.keyword_search("erasure", 10)
    assert [c for c, _ in res] == [ERASURE]
    assert res[0][1] > 0
    # "forgotten" only appears in the title
    assert [c.id for c, _ in filled.keyword_search("forgotten", 10)] == [ERASURE.id]
    # "recital" only appears in the ref
    assert [c.id for c, _ in filled.keyword_search("recital", 10)] == [RECITAL.id]


@pytest.mark.integration
def test_keyword_search_is_or_query_ordered_by_rank(filled):
    res = filled.keyword_search("personal data prohibited", 10)
    assert {c.id for c, _ in res} == {ERASURE.id, RECITAL.id, AI_PRACTICES.id}
    scores = [s for _, s in res]
    assert scores == sorted(scores, reverse=True)
    assert len(filled.keyword_search("personal data prohibited", 2)) == 2


@pytest.mark.integration
def test_keyword_search_regulation_filter(filled):
    assert {c.id for c, _ in filled.keyword_search("personal data", 10, regulation="GDPR")} == {
        ERASURE.id,
        RECITAL.id,
    }
    assert filled.keyword_search("personal data", 10, regulation="AI_ACT") == []


@pytest.mark.integration
def test_keyword_search_ties_are_ordered_by_id(store):
    b = chunk("GDPR:test_b", "GDPR", "article", "GDPR Art. 90", "Same", "Zebra quokka text.")
    a = chunk("GDPR:test_a", "GDPR", "article", "GDPR Art. 90", "Same", "Zebra quokka text.")
    store.upsert([b, a], [unit(3), unit(4)])
    res = store.keyword_search("zebra", 10)
    assert [c.id for c, _ in res] == ["GDPR:test_a", "GDPR:test_b"]
    assert res[0][1] == pytest.approx(res[1][1])


# Length normalisation (§6: ORDER BY ts_rank_cd(tsv, query, 2)). One short chunk that is about
# the term, and two long chunks that mention it as often (once) or more often (twice). Plain
# ts_rank_cd ranks long_more first and breaks the short/long_same tie by id (aa_ < zz_);
# dividing by document length puts the short chunk first.
SHORT_FOCUSED = chunk(
    "GDPR:zz_short",
    "GDPR",
    "article",
    "GDPR Art. 90",
    "",
    "Pseudonymisation reduces the risks to data subjects.",
)
LONG_SAME = chunk(
    "GDPR:aa_long_same",
    "GDPR",
    "article",
    "GDPR Art. 91",
    "",
    "Pseudonymisation is one of several safeguards. "
    + " ".join(f"safeguard{i:03d}" for i in range(150))
    + ".",
)
LONG_MORE = chunk(
    "GDPR:ab_long_more",
    "GDPR",
    "article",
    "GDPR Art. 92",
    "",
    "Pseudonymisation is one of several safeguards. "
    + " ".join(f"measure{i:03d}" for i in range(150))
    + ". Pseudonymisation again.",
)
LENGTH_CHUNKS = [LONG_SAME, LONG_MORE, SHORT_FOCUSED]


@pytest.fixture
def length_filled(store):
    assert store.upsert(LENGTH_CHUNKS, [unit(5), unit(6), unit(7)]) == 3
    return store


def _direct_ranks(pg_dsn, pg_table, rank_expression: str) -> list[tuple[str, float]]:
    """Rank the table's rows for 'pseudonymisation' with an explicit ts_rank_cd expression."""
    from psycopg import sql

    query = sql.SQL(
        "SELECT id, " + rank_expression + " AS score FROM {}, to_tsquery('english', %s) AS q "
        "WHERE tsv @@ q ORDER BY score DESC, id"
    ).format(sql.Identifier(pg_table))
    return [(i, float(s)) for i, s in _fetch(pg_dsn, query, ("pseudonymisation",))]


@pytest.mark.integration
def test_keyword_search_ranks_short_focused_chunk_above_long_chunks(length_filled):
    res = length_filled.keyword_search("pseudonymisation", 10)
    assert [c.id for c, _ in res] == [SHORT_FOCUSED.id, LONG_MORE.id, LONG_SAME.id]
    assert res[0][0] == SHORT_FOCUSED
    assert res[0][1] > res[1][1] > res[2][1] > 0
    assert [c.id for c, _ in length_filled.keyword_search("pseudonymisation", 1)] == [
        SHORT_FOCUSED.id
    ]
    assert [c.id for c, _ in length_filled.keyword_search("Pseudonymisation?", 1, "GDPR")] == [
        SHORT_FOCUSED.id
    ]


@pytest.mark.integration
def test_keyword_search_score_is_length_normalised_ts_rank_cd(length_filled, pg_dsn, pg_table):
    plain = _direct_ranks(pg_dsn, pg_table, "ts_rank_cd(tsv, q)")
    normalised = _direct_ranks(pg_dsn, pg_table, "ts_rank_cd(tsv, q, 2)")
    # guard: the fixture really separates the two rankings
    assert [i for i, _ in plain] == [LONG_MORE.id, LONG_SAME.id, SHORT_FOCUSED.id]
    assert [i for i, _ in normalised] == [SHORT_FOCUSED.id, LONG_MORE.id, LONG_SAME.id]

    res = length_filled.keyword_search("pseudonymisation", 10)
    assert [(c.id, s) for c, s in res] == [(i, pytest.approx(s, rel=1e-6)) for i, s in normalised]


@pytest.mark.integration
def test_keyword_search_without_tokens_returns_empty(filled):
    assert filled.keyword_search("?!", 10) == []
    assert filled.keyword_search("", 10) == []


@pytest.mark.integration
def test_keyword_search_injection_looking_input_is_harmless(filled, pg_dsn, pg_table):
    assert filled.keyword_search("'); DROP TABLE x; --", 10) == []
    filled.keyword_search(f"'); DROP TABLE {pg_table}; --", 10)
    filled.keyword_search(f"x') OR 1=1; DELETE FROM {pg_table}; --", 10)
    assert filled.count() == 3
    assert _fetch(pg_dsn, "SELECT count(*) FROM pg_tables WHERE tablename = %s", (pg_table,)) == [
        (1,)
    ]


@pytest.mark.integration
def test_reset_empties_the_table_and_keeps_it_usable(filled):
    filled.reset()
    assert filled.count() == 0
    assert filled.upsert([RECITAL], [unit(5)]) == 1
    assert filled.count() == 1


# --------------------------------------------------------------------------------------
# no SQL for token-less keyword queries
# --------------------------------------------------------------------------------------


@pytest.mark.integration
def test_keyword_search_without_tokens_sends_no_sql(filled, monkeypatch):
    import psycopg

    sent: list[object] = []
    real_cursor_execute = psycopg.Cursor.execute
    real_conn_execute = psycopg.Connection.execute

    def cursor_execute(self, query, params=None, **kwargs):
        sent.append(query)
        return real_cursor_execute(self, query, params, **kwargs)

    def conn_execute(self, query, params=None, **kwargs):
        sent.append(query)
        return real_conn_execute(self, query, params, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", cursor_execute)
    monkeypatch.setattr(psycopg.Connection, "execute", conn_execute)

    for query in ("", "   ", "?!", "—…‘’", "&|!():*<->"):
        assert filled.keyword_search(query, 10) == []
        assert filled.keyword_search(query, 10, regulation="GDPR") == []
    assert sent == []

    # the spy does see real queries
    assert [c.id for c, _ in filled.keyword_search("erasure", 10)] == [ERASURE.id]
    assert sent


# --------------------------------------------------------------------------------------
# filtered vector search through the HNSW index returns k rows even for k > 40
# --------------------------------------------------------------------------------------

# Force the planner onto the HNSW index for this small table (a real corpus uses it anyway).
HNSW_PLANNER_OPTIONS = "-c enable_seqscan=off -c enable_bitmapscan=off -c enable_sort=off"


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


@pytest.mark.integration
def test_vector_search_returns_k_rows_through_hnsw_with_and_without_filter(
    pg_dsn, pg_table, monkeypatch
):
    monkeypatch.setenv("PGOPTIONS", HNSW_PLANNER_OPTIONS)
    rng = random.Random(20261125)
    chunks, embeddings = [], []
    for i in range(400):
        regulation = "GDPR" if i % 4 == 0 else "AI_ACT"
        chunks.append(
            chunk(f"{regulation}:t_{i:04d}", regulation, "article", f"Ref {i}", "", f"Text {i}.")
        )
        embeddings.append([rng.uniform(-1.0, 1.0) for _ in range(DIM)])
    query = [rng.uniform(-1.0, 1.0) for _ in range(DIM)]

    store = PgStore(pg_dsn, dim=DIM, table=pg_table)
    try:
        store.init_schema()
        assert store.upsert(chunks, embeddings) == 400
        assert store.count("GDPR") == 100

        # guard: with these planner settings the filtered query really walks the HNSW index
        plan = "\n".join(
            row[0]
            for row in _fetch(
                pg_dsn,
                f'EXPLAIN SELECT id FROM "{pg_table}" WHERE regulation = %s '
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                ("GDPR", _vector_literal(query), 50),
            )
        )
        assert "Index Scan" in plan and "Order By: (embedding <=>" in plan, plan

        for regulation, k in (("GDPR", 50), ("AI_ACT", 45), (None, 60)):
            res = store.vector_search(query, k, regulation=regulation)
            assert len(res) == k, (regulation, k, len(res))
            assert len({c.id for c, _ in res}) == k
            if regulation is not None:
                assert {c.regulation for c, _ in res} == {regulation}
            scores = [s for _, s in res]
            assert scores == sorted(scores, reverse=True)
    finally:
        store.close()


# --------------------------------------------------------------------------------------
# reconnect after the server drops the connection
# --------------------------------------------------------------------------------------


@pytest.mark.integration
def test_store_reconnects_after_its_backend_is_terminated(pg_dsn, pg_table, monkeypatch):
    app_name = f"cqa_reconnect_{secrets.token_hex(4)}"
    monkeypatch.setenv("PGAPPNAME", app_name)  # tags the store's own connection
    others = "application_name = %s AND pid <> pg_backend_pid()"

    store = PgStore(pg_dsn, dim=DIM, table=pg_table)
    try:
        store.init_schema()
        store.upsert([ERASURE], [unit(0)])
        assert store.count() == 1

        killed = _fetch(
            pg_dsn,
            f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE {others}",
            (app_name,),
        )
        assert killed == [(True,)], killed
        deadline = time.monotonic() + 5
        while _fetch(
            pg_dsn, f"SELECT count(*) FROM pg_stat_activity WHERE {others}", (app_name,)
        ) != [(0,)]:
            assert time.monotonic() < deadline, "backend did not go away"
            time.sleep(0.05)

        try:  # the first call after the drop may still fail once
            store.count()
        except Exception:
            pass
        assert store.count() == 1
        assert [c.id for c, _ in store.vector_search(unit(0), 1)] == [ERASURE.id]
        assert [c.id for c, _ in store.keyword_search("erasure", 5)] == [ERASURE.id]
    finally:
        store.close()
