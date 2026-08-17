"""Durable ingestion queue backed by Postgres (see migrations/002_jobs.sql).

Why Postgres and not Redis/Celery: the service already depends on Postgres, so
this reuses it — jobs survive process restarts and can be drained by several
workers or processes at once, with no extra infrastructure.

Mechanics:
- ``enqueue`` = one small INSERT + NOTIFY. This is the only DB work on the chat
  path, so ``add()`` stays fast.
- Workers claim a job atomically with ``FOR UPDATE SKIP LOCKED`` so concurrent
  workers never grab the same row. The claim also re-picks jobs stuck in
  ``processing`` past the visibility timeout (a crashed worker), so nothing is
  stranded — no separate reaper needed.
- On success the row is deleted; on failure it goes back to ``pending`` until
  ``max_attempts``, then it's parked as ``failed`` (a dead-letter you can inspect).
- Delivery is at-least-once; ``memories`` has a unique key so retried inserts are
  ignored (idempotent).
- ``LISTEN/NOTIFY`` wakes idle workers immediately; a poll interval bounds latency
  if a notification is ever missed.
"""

from __future__ import annotations

import asyncio
import json
import logging

import asyncpg

from ..config import Settings
from .base import IngestHandler

logger = logging.getLogger(__name__)

_CHANNEL = "memory_jobs"

# Atomically claim the next runnable job: either a pending one, or one stuck in
# processing longer than the visibility timeout. SKIP LOCKED lets many workers
# claim in parallel without contention.
_CLAIM_SQL = """
UPDATE memory_jobs
SET status = 'processing', locked_at = now(), attempts = attempts + 1
WHERE id = (
    SELECT id FROM memory_jobs
    WHERE status = 'pending'
       OR (status = 'processing'
           AND locked_at < now() - ($1 || ' seconds')::interval)
    ORDER BY id
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
RETURNING id, user_id, message, metadata, attempts;
"""


class PostgresTaskQueue:
    """Postgres-backed, restart-durable ingestion queue."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        *,
        concurrency: int = 2,
        max_attempts: int = 5,
        visibility_timeout_s: int = 60,
        poll_interval_s: float = 5.0,
        owns_pool: bool = True,
    ) -> None:
        self._pool = pool
        self._concurrency = concurrency
        self._max_attempts = max_attempts
        self._visibility_timeout_s = visibility_timeout_s
        self._poll_interval_s = poll_interval_s
        self._owns_pool = owns_pool

        self._handler: IngestHandler | None = None
        self._workers: list[asyncio.Task] = []
        self._listen_conn: asyncpg.Connection | None = None
        self._wakeup = asyncio.Event()
        self._inflight = 0
        self._running = False

    @classmethod
    async def connect(cls, settings: Settings) -> "PostgresTaskQueue":
        pool = await asyncpg.create_pool(settings.database_url)
        return cls(
            pool,
            concurrency=settings.queue_concurrency,
            max_attempts=settings.job_max_attempts,
            visibility_timeout_s=settings.job_visibility_timeout_s,
            poll_interval_s=settings.job_poll_interval_s,
            owns_pool=True,
        )

    # -- producer side -----------------------------------------------------

    async def enqueue(
        self, user_id: str, message: str, metadata: dict | None = None
    ) -> None:
        await self._pool.execute(
            """
            INSERT INTO memory_jobs (user_id, message, metadata)
            VALUES ($1, $2, $3)
            """,
            user_id,
            message,
            json.dumps(metadata or {}),
        )
        # Wake a worker now; workers also poll, so a lost notify only adds latency.
        await self._pool.execute(f"NOTIFY {_CHANNEL}")

    async def purge_user(self, user_id: str) -> int:
        """Drop this user's not-yet-processed jobs (part of "forget me").

        Only removes rows still queued/parked; a job already in flight finishes,
        but its write is undone by ``store.delete_user`` in ``Memory.forget``.
        """
        result = await self._pool.execute(
            "DELETE FROM memory_jobs WHERE user_id = $1", user_id
        )
        try:
            return int(result.rsplit(" ", 1)[-1])
        except (ValueError, AttributeError):
            return 0

    # -- consumer side -----------------------------------------------------

    async def start(self, handler: IngestHandler) -> None:
        if self._running:
            return
        self._handler = handler
        self._running = True

        self._listen_conn = await self._pool.acquire()
        await self._listen_conn.add_listener(_CHANNEL, self._on_notify)

        self._workers = [
            asyncio.create_task(self._run(), name=f"ucm-pg-worker-{i}")
            for i in range(self._concurrency)
        ]

    def _on_notify(self, *_args: object) -> None:
        self._wakeup.set()

    async def _run(self) -> None:
        while self._running:
            claimed = await self._claim_and_process_one()
            if claimed:
                continue  # keep draining while there is work
            # Idle: wait for a NOTIFY or fall back to the poll interval.
            try:
                await asyncio.wait_for(
                    self._wakeup.wait(), timeout=self._poll_interval_s
                )
            except asyncio.TimeoutError:
                pass
            self._wakeup.clear()

    async def _claim_and_process_one(self) -> bool:
        row = await self._pool.fetchrow(_CLAIM_SQL, str(self._visibility_timeout_s))
        if row is None:
            return False

        self._inflight += 1
        try:
            metadata = json.loads(row["metadata"]) if row["metadata"] else {}
            assert self._handler is not None
            await self._handler(row["user_id"], row["message"], metadata)
        except asyncio.CancelledError:
            # Leave the row 'processing'; the visibility timeout re-queues it.
            raise
        except Exception:
            logger.exception("ingestion job %s failed", row["id"])
            await self._mark_failed_or_retry(row["id"], row["attempts"])
            return True
        else:
            await self._pool.execute("DELETE FROM memory_jobs WHERE id = $1", row["id"])
            return True
        finally:
            self._inflight -= 1

    async def _mark_failed_or_retry(self, job_id: int, attempts: int) -> None:
        status = "failed" if attempts >= self._max_attempts else "pending"
        await self._pool.execute(
            "UPDATE memory_jobs SET status = $2 WHERE id = $1", job_id, status
        )
        if status == "failed":
            logger.error("ingestion job %s parked as failed after %d attempts",
                         job_id, attempts)

    # -- lifecycle ---------------------------------------------------------

    async def drain(self) -> None:
        """Wait until no runnable jobs remain and none are in flight (this process)."""
        while True:
            if self._inflight == 0:
                pending = await self._pool.fetchval(
                    "SELECT count(*) FROM memory_jobs WHERE status IN ('pending', 'processing')"
                )
                if pending == 0:
                    return
            self._wakeup.set()  # nudge workers to pick up remaining jobs
            await asyncio.sleep(0.02)

    async def aclose(self) -> None:
        if not self._running:
            return
        self._running = False
        self._wakeup.set()  # unblock idle workers so they can exit

        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        if self._listen_conn is not None:
            await self._listen_conn.remove_listener(_CHANNEL, self._on_notify)
            await self._pool.release(self._listen_conn)
            self._listen_conn = None

        if self._owns_pool:
            await self._pool.close()
