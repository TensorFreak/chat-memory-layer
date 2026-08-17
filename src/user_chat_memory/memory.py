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
        # Set only for instances built via ``from_env_sync`` (see collect_sync).
        self._loop_thread: "_LoopThread | None" = None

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

    @classmethod
    def from_env_sync(cls, env: dict[str, str] | None = None) -> "Memory":
        """Construction for **synchronous** hosts (Flask/Django, no event loop).

        ``from_env`` + the asyncpg pools it creates are bound to the event loop
        that is running when they are constructed. A sync host has no such loop,
        and ``asyncio.run`` would create (and then close) a *different* loop per
        call, detaching the pool. So this owns a single long-lived background
        loop thread and builds everything on it; ``collect_sync`` / ``add_sync``
        / ``forget_sync`` then dispatch onto that same loop. Pair with
        ``close_sync()`` at shutdown.
        """
        thread = _LoopThread()
        memory = thread.run(cls.from_env(env))
        thread.run(memory.start())
        memory._loop_thread = thread
        return memory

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

    # -- erasure (GDPR/CCPA "forget me") ----------------------------------

    async def forget(self, user_id: str) -> int:
        """Delete everything stored for ``user_id`` and drop pending jobs.

        Returns the number of stored memories removed. Also purges the user's
        not-yet-processed ingestion jobs when the queue supports it, so a
        just-enqueued message can't repopulate memory right after erasure.
        """
        purge = getattr(self._queue, "purge_user", None)
        if purge is not None:
            await purge(user_id)
        return await self._store.delete_user(user_id)

    # -- blocking wrappers for synchronous hosts --------------------------

    def collect_sync(
        self, user_id: str, user_question: str, *, top_k: int | None = None
    ) -> list[MemoryItem]:
        """Blocking ``collect`` for non-async hosts. Requires ``from_env_sync``."""
        return self._run_sync(self.collect(user_id, user_question, top_k=top_k))

    def add_sync(
        self, user_id: str, message: str, *, metadata: dict | None = None
    ) -> None:
        """Blocking ``add`` for non-async hosts. Requires ``from_env_sync``."""
        return self._run_sync(self.add(user_id, message, metadata=metadata))

    def forget_sync(self, user_id: str) -> int:
        """Blocking ``forget`` for non-async hosts. Requires ``from_env_sync``."""
        return self._run_sync(self.forget(user_id))

    def close_sync(self) -> None:
        """Drain, close resources, and stop the background loop thread."""
        if self._loop_thread is None:
            import asyncio

            asyncio.run(self.aclose())
            return
        self._loop_thread.run(self.aclose())
        self._loop_thread.close()
        self._loop_thread = None

    def _run_sync(self, coro):
        """Run ``coro`` on the owning loop so asyncpg's loop affinity holds."""
        if self._loop_thread is not None:
            return self._loop_thread.run(coro)
        # No owning loop thread: only safe for loop-agnostic stubs, but a fresh
        # loop is the best we can do. Real (asyncpg) hosts must use from_env_sync.
        import asyncio

        return asyncio.run(coro)


def _rrf_scores(rankings: Sequence[Sequence[int]], k: int) -> dict[int, float]:
    from .retrieval.fusion import reciprocal_rank_fusion

    return reciprocal_rank_fusion(rankings, k=k)


class _LoopThread:
    """A dedicated event loop running in a daemon thread.

    Lets a synchronous host own a single long-lived loop so every async
    resource (notably the asyncpg pool, which is loop-bound) is created and used
    on the *same* loop across calls. See ``Memory.from_env_sync``.
    """

    def __init__(self) -> None:
        import asyncio
        import threading

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="ucm-sync-loop", daemon=True
        )
        self._thread.start()

    def run(self, coro):
        """Submit ``coro`` to the loop thread and block for its result."""
        import asyncio

        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        self._loop.close()
