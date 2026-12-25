import os
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5433/ml_rag"


def get_connection(dsn: str | None = None) -> psycopg.Connection:
    return psycopg.connect(
        dsn or os.getenv("DATABASE_URL", DEFAULT_DSN),
        row_factory=dict_row,
        autocommit=True,
    )


def to_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def upsert_source_chunks(
    conn: psycopg.Connection,
    source: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> None:
    """Атомарно заменяет источник и его чанки (PK (source_kind, source_id) + ON DELETE CASCADE)."""
    with conn.transaction():
        conn.execute(
            "DELETE FROM ml.index_sources WHERE source_kind = %s AND source_id = %s",
            (source["source_kind"], source["source_id"]),
        )
        conn.execute(
            """
            INSERT INTO ml.index_sources (
                source_kind, source_id, version, scope_kind,
                chat_id, project_id, state, embedding_model
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                source["source_kind"],
                source["source_id"],
                source["version"],
                source["scope_kind"],
                source.get("chat_id"),
                source.get("project_id"),
                source.get("state", "ready"),
                source.get("embedding_model"),
            ),
        )
        for chunk in chunks:
            conn.execute(
                """
                INSERT INTO ml.chunks (
                    source_kind, source_id, version, ordinal,
                    locator, text, token_count, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::extensions.vector)
                """,
                (
                    source["source_kind"],
                    source["source_id"],
                    source["version"],
                    chunk["ordinal"],
                    Jsonb(chunk["locator"]) if chunk.get("locator") is not None else None,
                    chunk["text"],
                    chunk["token_count"],
                    to_pgvector(chunk["embedding"]),
                ),
            )


def set_source_state(conn: psycopg.Connection, source_kind: str, source_id: str, state: str) -> None:
    with conn.transaction():
        conn.execute(
            """
            UPDATE ml.index_sources
               SET state = %s, updated_at = now()
             WHERE source_kind = %s AND source_id = %s
            """,
            (state, source_kind, source_id),
        )


def search_chunks(
    conn: psycopg.Connection,
    query_embedding: list[float],
    scope_kind: str,
    *,
    project_id: str | None = None,
    chat_id: str | None = None,
    version: str | None = None,
    exclude_source_ids: list[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    q_vec = to_pgvector(query_embedding)
    conditions = ["s.state = 'ready'", "s.scope_kind = %s"]
    params: list[Any] = [q_vec, scope_kind]

    if scope_kind == "project":
        if not project_id:
            raise ValueError("project_id is required when scope_kind='project'")
        conditions.append("s.project_id = %s")
        params.append(project_id)
        if chat_id:
            conditions.append("s.chat_id = %s")
            params.append(chat_id)
    elif scope_kind == "personal":
        if not chat_id:
            raise ValueError("chat_id is required when scope_kind='personal'")
        conditions.append("s.chat_id = %s")
        params.append(chat_id)

    if version is not None:
        conditions.append("s.version = %s")
        params.append(version)

    if exclude_source_ids:
        conditions.append("NOT (s.source_id = ANY(%s::uuid[]))")
        params.append([str(uid) for uid in exclude_source_ids])

    where_sql = " AND ".join(conditions)
    # Явная схема OPERATOR(extensions.<=>) работает при любом search_path соединения
    sql = f"""
        SELECT
            c.id,
            c.source_kind,
            c.source_id,
            c.version,
            c.ordinal,
            c.locator,
            c.text,
            c.token_count,
            s.scope_kind,
            s.project_id,
            s.chat_id,
            1 - (c.embedding OPERATOR(extensions.<=>) %s::extensions.vector) AS similarity
        FROM ml.chunks c
        JOIN ml.index_sources s
          ON s.source_kind = c.source_kind
         AND s.source_id = c.source_id
         AND s.version = c.version
        WHERE {where_sql}
        ORDER BY c.embedding OPERATOR(extensions.<=>) %s::extensions.vector ASC
        LIMIT %s
    """
    params.extend([q_vec, top_k])
    return list(conn.execute(sql, params).fetchall())
