"""Postgres + pgvector implementation of ``MemoryStore``.

Only vector search happens here; BM25 re-ranking is done in Python by the caller.
Uses an asyncpg pool with the pgvector type registered on each connection.
"""

from __future__ import annotations

import json
from typing import Sequence

import asyncpg
from pgvector.asyncpg import register_vector

from ..config import Settings
from ..models import ExtractedFact, MemoryItem


async def _init_connection(conn: asyncpg.Connection) -> None:
    await register_vector(conn)


class PostgresMemoryStore:
    """Stores memories in a ``memories`` table (see migrations/001_init.sql)."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @classmethod
    async def connect(cls, settings: Settings) -> "PostgresMemoryStore":
        """Create a connection pool with pgvector registered."""
        pool = await asyncpg.create_pool(
            settings.database_url, init=_init_connection
        )
        return cls(pool)

    async def aclose(self) -> None:
        await self._pool.close()

    async def add_memories(
        self,
        user_id: str,
        facts: Sequence[ExtractedFact],
        embeddings: Sequence[Sequence[float]],
        metadata: dict | None = None,
    ) -> None:
        if not facts:
            return
        if len(facts) != len(embeddings):
            raise ValueError("facts and embeddings must be the same length")

        meta_json = json.dumps(metadata or {})
        rows = [
            (user_id, fact.content, fact.kind, list(embedding), meta_json)
            for fact, embedding in zip(facts, embeddings)
        ]
        # ON CONFLICT makes re-inserts harmless: the queue is at-least-once, so a
        # retried job must not create duplicate memories (see 002_jobs.sql).
        await self._pool.executemany(
            """
            INSERT INTO memories (user_id, content, kind, embedding, metadata)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (user_id, md5(content)) DO NOTHING
            """,
            rows,
        )

    async def vector_search(
        self, user_id: str, query_embedding: Sequence[float], limit: int
    ) -> list[MemoryItem]:
        rows = await self._pool.fetch(
            """
            SELECT id, user_id, content, kind, metadata, created_at
            FROM memories
            WHERE user_id = $1
            ORDER BY embedding <=> $2
            LIMIT $3
            """,
            user_id,
            list(query_embedding),
            limit,
        )
        return [
            MemoryItem(
                id=row["id"],
                user_id=row["user_id"],
                content=row["content"],
                kind=row["kind"],
                metadata=_load_metadata(row["metadata"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]


def _load_metadata(value: object) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, (str, bytes, bytearray)):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, ValueError):
            return {}
    return {}
