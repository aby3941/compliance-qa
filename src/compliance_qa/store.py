"""Chunk storage in Postgres: pgvector for similarity search, full-text search for keywords."""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql

from compliance_qa.models import Chunk

_TABLE_NAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_TOKEN = re.compile(r"[A-Za-z0-9]+")
_CHUNK_COLUMNS = ("id", "regulation", "kind", "ref", "title", "text", "url")
_WHERE_REGULATION = sql.SQL(" WHERE regulation = %s")
_AND_REGULATION = sql.SQL(" AND regulation = %s")


def to_or_tsquery(query: str) -> str | None:
    """Free text -> safe `to_tsquery` input that ORs every distinct alphanumeric token."""
    tokens = dict.fromkeys(token.lower() for token in _TOKEN.findall(query))
    return " | ".join(tokens) if tokens else None


class PgStore:
    """One table of chunks with an HNSW vector index and a GIN full-text index."""

    def __init__(self, dsn: str, dim: int, table: str = "chunks"):
        if not _TABLE_NAME.fullmatch(table):
            raise ValueError(f"Invalid table name: {table!r}")
        if dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dim}")
        self.dsn = dsn
        self.dim = dim
        self.table = table
        self._conn: psycopg.Connection | None = None
        # The API serves requests from a thread pool; only one thread may (re)open the connection.
        self._conn_lock = threading.Lock()

    # ----------------------------------------------------------------------------------
    # schema
    # ----------------------------------------------------------------------------------

    def init_schema(self) -> None:
        table = sql.Identifier(self.table)
        statements = [
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {table} ("
                " id text PRIMARY KEY,"
                " regulation text NOT NULL,"
                " kind text NOT NULL,"
                " ref text NOT NULL,"
                " title text NOT NULL,"
                " text text NOT NULL,"
                " url text NOT NULL,"
                " embedding vector({dim}) NOT NULL,"
                " tsv tsvector GENERATED ALWAYS AS"
                " (to_tsvector('english', ref || ' ' || title || ' ' || text)) STORED"
                ")"
            ).format(table=table, dim=sql.Literal(self.dim)),
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {name} ON {table} "
                "USING hnsw (embedding vector_cosine_ops)"
            ).format(name=self._index_name("embedding"), table=table),
            sql.SQL("CREATE INDEX IF NOT EXISTS {name} ON {table} USING gin (tsv)").format(
                name=self._index_name("tsv"), table=table
            ),
            sql.SQL("CREATE INDEX IF NOT EXISTS {name} ON {table} (regulation)").format(
                name=self._index_name("regulation"), table=table
            ),
        ]
        conn = self._connection()
        with conn.transaction():
            for statement in statements:
                conn.execute(statement)

    def reset(self) -> None:
        self._connection().execute(
            sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(self.table))
        )
        self.init_schema()

    # ----------------------------------------------------------------------------------
    # writes and counts
    # ----------------------------------------------------------------------------------

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(f"Got {len(chunks)} chunks but {len(embeddings)} embeddings")
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            if len(embedding) != self.dim:
                raise ValueError(
                    f"Embedding for {chunk.id} has {len(embedding)} values, expected {self.dim}"
                )
        if not chunks:
            return 0
        columns = sql.SQL(", ").join(map(sql.Identifier, (*_CHUNK_COLUMNS, "embedding")))
        updates = sql.SQL(", ").join(
            sql.SQL("{col} = EXCLUDED.{col}").format(col=sql.Identifier(name))
            for name in (*_CHUNK_COLUMNS[1:], "embedding")
        )
        statement = sql.SQL(
            "INSERT INTO {table} ({columns}) VALUES ({values}) "
            "ON CONFLICT (id) DO UPDATE SET {updates}"
        ).format(
            table=sql.Identifier(self.table),
            columns=columns,
            values=sql.SQL(", ").join(sql.Placeholder() * (len(_CHUNK_COLUMNS) + 1)),
            updates=updates,
        )
        rows = [
            (*(getattr(chunk, name) for name in _CHUNK_COLUMNS), Vector(list(embedding)))
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        conn = self._connection()
        with conn.transaction(), conn.cursor() as cursor:
            cursor.executemany(statement, rows)
        return len(rows)

    def count(self, regulation: str | None = None) -> int:
        where, params = self._regulation_filter(regulation)
        statement = sql.SQL("SELECT count(*) FROM {table}{where}").format(
            table=sql.Identifier(self.table), where=where
        )
        row = self._connection().execute(statement, params).fetchone()
        return int(row[0])

    # ----------------------------------------------------------------------------------
    # search
    # ----------------------------------------------------------------------------------

    def vector_search(
        self, embedding: Sequence[float], k: int, regulation: str | None = None
    ) -> list[tuple[Chunk, float]]:
        """Nearest chunks by cosine distance; score = cosine similarity."""
        vector = Vector(list(embedding))
        where, filter_params = self._regulation_filter(regulation)
        statement = sql.SQL(
            "SELECT {columns}, 1 - (embedding <=> %s) AS score FROM {table}{where} "
            "ORDER BY embedding <=> %s LIMIT %s"
        ).format(columns=self._chunk_columns(), table=sql.Identifier(self.table), where=where)
        return self._search(statement, (vector, *filter_params, vector, k))

    def keyword_search(
        self, query: str, k: int, regulation: str | None = None
    ) -> list[tuple[Chunk, float]]:
        """Full-text OR search ranked by length-normalised `ts_rank_cd`; ties are ordered by id.

        Normalisation flag 2 divides the rank by document length, so a long chunk that mentions
        a query word once no longer beats a short chunk that is about it.
        """
        tsquery = to_or_tsquery(query)
        if tsquery is None:
            return []
        where, filter_params = self._regulation_filter(regulation, _AND_REGULATION)
        statement = sql.SQL(
            "SELECT {columns}, ts_rank_cd(tsv, q, 2) AS score "
            "FROM {table}, to_tsquery('english', %s) AS q "
            "WHERE tsv @@ q{where} ORDER BY score DESC, id LIMIT %s"
        ).format(columns=self._chunk_columns(), table=sql.Identifier(self.table), where=where)
        return self._search(statement, (tsquery, *filter_params, k))

    def close(self) -> None:
        with self._conn_lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    # ----------------------------------------------------------------------------------
    # helpers
    # ----------------------------------------------------------------------------------

    def _connection(self) -> psycopg.Connection:
        """The store's single autocommit connection, opened on first use.

        It is reopened if it was lost (database restart, network drop), so a long-running
        server recovers on the next request instead of failing until it is restarted.
        """
        with self._conn_lock:
            if self._conn is None or self._conn.closed:
                self._conn = self._open_connection()
            return self._conn

    def _open_connection(self) -> psycopg.Connection:
        conn = psycopg.connect(self.dsn, autocommit=True)
        try:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            # Keep scanning the HNSW graph until LIMIT rows pass a regulation filter.
            conn.execute("SET hnsw.iterative_scan = strict_order")
        except Exception:
            conn.close()
            raise
        return conn

    def _index_name(self, column: str) -> sql.Identifier:
        return sql.Identifier(f"{self.table}_{column}_idx")

    @staticmethod
    def _chunk_columns() -> sql.Composable:
        return sql.SQL(", ").join(map(sql.Identifier, _CHUNK_COLUMNS))

    @staticmethod
    def _regulation_filter(
        regulation: str | None, clause: sql.SQL = _WHERE_REGULATION
    ) -> tuple[sql.Composable, tuple[Any, ...]]:
        if regulation is None:
            return sql.SQL(""), ()
        return clause, (regulation,)

    def _search(
        self, statement: sql.Composable, params: tuple[Any, ...]
    ) -> list[tuple[Chunk, float]]:
        rows = self._connection().execute(statement, params).fetchall()
        n = len(_CHUNK_COLUMNS)
        return [(Chunk(*row[:n]), float(row[n])) for row in rows]
