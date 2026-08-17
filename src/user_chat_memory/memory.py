"""The public facade: ``Memory`` with ``add()`` and ``collect()``.

This is the whole integration surface for a host chat service:

    memory = await Memory.from_env()
    await memory.start()

    await memory.add(user_id, user_message)          # fire-and-forget
    hits = await memory.collect(user_id, question)   # awaited inline

    await memory.aclose()
"""

from __future__ import annotations

import logging
from typing import Callable, Sequence

from .config import Settings
from .embed.base import Embedder
from .extract.base import Extractor
from .models import MemoryItem
from .retrieval.bm25 import bm25_ranking, default_tokenizer
from .retrieval.fusion import fuse_to_order
from .store.base import MemoryStore
from .worker.base import IngestQueue
from .worker.background import InProcessTaskQueue

logger = logging.getLogger(__name__)


class Memory:
    """Architecture-agnostic user-memory layer.

    ``add`` is fire-and-forget (offloaded to the ``TaskQueue``); ``collect`` is
    awaited by the chat worker because its result feeds the model's context.
    """

    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        extractor: Extractor,
        *,
        queue: IngestQueue | None = None,
        candidate_pool: int = 50,
        top_k: int = 8,
        rrf_k: int = 60,
        tokenizer: Callable[[str], list[str]] = default_tokenizer,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._extractor = extractor
        self._queue = queue or InProcessTaskQueue()
        self._pool = candidate_pool
        self._top_k = top_k
        self._rrf_k = rrf_k
        self._tokenizer = tokenizer

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    async def from_env(cls, env: dict[str, str] | None = None) -> "Memory":
        """Batteries-included construction from environment variables.

        Uses the Postgres store, the durable Postgres ingestion queue, and the
        OpenAI-compatible embedder/extractor. Call ``await memory.start()``
        afterwards to launch the background workers.
        """
        from .embed.openai import OpenAIEmbedder
        from .extract.llm import LLMExtractor
        from .store.postgres import PostgresMemoryStore
        from .worker.postgres import PostgresTaskQueue

        settings = Settings.from_env(env)
        store = await PostgresMemoryStore.connect(settings)
        queue = await PostgresTaskQueue.connect(settings)
        return cls(
            store=store,
            embedder=OpenAIEmbedder.from_settings(settings),
            extractor=LLMExtractor.from_settings(settings),
            queue=queue,
            candidate_pool=settings.candidate_pool,
            top_k=settings.top_k,
            rrf_k=settings.rrf_k,
        )

    async def start(self) -> None:
        """Start the background workers. Call once during app startup."""
        await self._queue.start(self._ingest)

    async def drain(self) -> None:
        """Wait for all queued ``add`` jobs to finish, keeping workers running.

        Useful in tests ("write, then read it back") and for a graceful flush
        before shutdown.
        """
        await self._queue.drain()

    async def aclose(self) -> None:
        """Drain pending ingestion jobs and release resources."""
        await self._queue.aclose()
        close = getattr(self._store, "aclose", None)
        if close is not None:
            await close()

    async def __aenter__(self) -> "Memory":
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # -- write path (async / fire-and-forget) -----------------------------

    async def add(
        self, user_id: str, message: str, *, metadata: dict | None = None
    ) -> None:
        """Remember information from a user message.

        Returns as soon as the job is enqueued (a single small INSERT with the
        Postgres queue); extraction, embedding, and the memory write happen on a
        background worker so the chat path is never blocked.
        """
        await self._queue.enqueue(user_id, message, metadata)

    async def _ingest(
        self, user_id: str, message: str, metadata: dict | None
    ) -> None:
        facts = await self._extractor.extract(message)
        if not facts:
            return
        embeddings = await self._embedder.embed([f.content for f in facts])
        await self._store.add_memories(user_id, facts, embeddings, metadata)
        logger.debug("stored %d memories for user %s", len(facts), user_id)

    # -- read path (awaited inline) ---------------------------------------

    async def collect(
        self, user_id: str, user_question: str, *, top_k: int | None = None
    ) -> list[MemoryItem]:
        """Return the most relevant memories for ``user_question``.

        Pipeline: embed → pgvector candidate pool → BM25 re-rank → RRF fuse →
        top_k. The two rankings cover the same candidates, so fusion balances
        semantic similarity against lexical overlap.
        """
        k = top_k or self._top_k

        query_vec = await self._embedder.embed_one(user_question)
        candidates = await self._store.vector_search(
            user_id, query_vec, limit=self._pool
        )
        if not candidates:
            return []

        # Ranking 1: vector similarity (already ordered by the store).
        vector_rank = list(range(len(candidates)))

        # Ranking 2: BM25 over the same candidate contents.
        contents = [c.content for c in candidates]
        bm25_rank = bm25_ranking(user_question, contents, self._tokenizer)

        # Fuse the two rankings of candidate indices, then map back to items.
        fused_order = fuse_to_order([vector_rank, bm25_rank], k=self._rrf_k)
        scores = _rrf_scores([vector_rank, bm25_rank], k=self._rrf_k)

        results: list[MemoryItem] = []
        for idx in fused_order[:k]:
            item = candidates[idx]
            item.score = scores[idx]
            results.append(item)
        return results

    def collect_sync(
        self, user_id: str, user_question: str, *, top_k: int | None = None
    ) -> list[MemoryItem]:
        """Blocking wrapper for non-async hosts (Flask/Django).

        Runs ``collect`` on a fresh event loop. Do NOT call from inside a running
        loop — use ``await collect(...)`` there instead.
        """
        import asyncio

        return asyncio.run(self.collect(user_id, user_question, top_k=top_k))


def _rrf_scores(rankings: Sequence[Sequence[int]], k: int) -> dict[int, float]:
    from .retrieval.fusion import reciprocal_rank_fusion

    return reciprocal_rank_fusion(rankings, k=k)
