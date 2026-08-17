"""The storage seam.

The default implementation is Postgres + pgvector, but any store that can hold
vectors and do nearest-neighbour search fits behind this Protocol.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from ..models import ExtractedFact, MemoryItem


@runtime_checkable
class MemoryStore(Protocol):
    """Persists memories and does vector similarity search."""

    async def add_memories(
        self,
        user_id: str,
        facts: Sequence[ExtractedFact],
        embeddings: Sequence[Sequence[float]],
        metadata: dict | None = None,
    ) -> None:
        """Insert facts with their embeddings for ``user_id``."""
        ...

    async def vector_search(
        self, user_id: str, query_embedding: Sequence[float], limit: int
    ) -> list[MemoryItem]:
        """Return up to ``limit`` of the user's memories, most similar first."""
        ...

    async def delete_user(self, user_id: str) -> int:
        """Erase every memory for ``user_id``. Returns rows removed."""
        ...
