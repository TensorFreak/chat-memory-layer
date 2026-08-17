"""In-process asyncio ingestion queue (zero-infra fallback / tests).

Buffers jobs in memory and drains them on a small pool of asyncio tasks. Fast and
dependency-free, but jobs are lost on process exit and can't be shared across
processes. Use ``PostgresTaskQueue`` for durability; this exists for offline demos
and unit tests.
"""

from __future__ import annotations

import asyncio
import logging

from .base import IngestHandler

logger = logging.getLogger(__name__)

_Job = tuple[str, str, "dict | None"]


class InProcessTaskQueue:
    """A bounded asyncio queue drained by ``concurrency`` worker tasks."""

    def __init__(self, concurrency: int = 2, max_queue: int = 1000) -> None:
        self._queue: asyncio.Queue[_Job] = asyncio.Queue(maxsize=max_queue)
        self._concurrency = concurrency
        self._handler: IngestHandler | None = None
        self._workers: list[asyncio.Task] = []
        self._running = False

    async def enqueue(
        self, user_id: str, message: str, metadata: dict | None = None
    ) -> None:
        """Buffer a job. Drops it (with a warning) if the buffer is full, so a
        backlog of memory writes can never stall the chat path."""
        try:
            self._queue.put_nowait((user_id, message, metadata))
        except asyncio.QueueFull:
            logger.warning("memory queue full; dropping ingestion job")

    async def start(self, handler: IngestHandler) -> None:
        if self._running:
            return
        self._handler = handler
        self._running = True
        self._workers = [
            asyncio.create_task(self._run(), name=f"ucm-worker-{i}")
            for i in range(self._concurrency)
        ]

    async def _run(self) -> None:
        assert self._handler is not None
        while True:
            user_id, message, metadata = await self._queue.get()
            try:
                await self._handler(user_id, message, metadata)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("background ingestion job failed")
            finally:
                self._queue.task_done()

    async def drain(self) -> None:
        """Wait until all queued jobs have finished, leaving workers running."""
        await self._queue.join()

    async def aclose(self) -> None:
        if not self._running:
            return
        await self._queue.join()
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._running = False
