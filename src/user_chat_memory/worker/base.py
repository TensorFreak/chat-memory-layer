"""The background-ingestion seam.

``add()`` must never block the chat request path, so it hands the *ingestion
payload* (user_id, message, metadata) to an ``IngestQueue`` and returns. A pool
of workers later drains the queue, calling a single registered handler that does
extract -> embed -> insert.

The interface is payload-based (data, not a callable) precisely so a durable,
out-of-process backend like Postgres can persist jobs. Two implementations ship:
``PostgresTaskQueue`` (default, survives restarts) and ``InProcessTaskQueue``
(zero-infra, for tests/offline). Swapping in Celery/Arq means implementing this
Protocol and nothing else.
"""

from __future__ import annotations

from typing import Awaitable, Callable, Optional, Protocol, runtime_checkable

# The work a queue performs per job: consume one ingestion payload.
IngestHandler = Callable[[str, str, Optional[dict]], Awaitable[None]]


@runtime_checkable
class IngestQueue(Protocol):
    """Buffers ingestion payloads off the caller's critical path."""

    async def enqueue(
        self, user_id: str, message: str, metadata: dict | None = None
    ) -> None:
        """Persist/buffer a job and return promptly (does not process it)."""
        ...

    async def start(self, handler: IngestHandler) -> None:
        """Begin draining the queue, invoking ``handler`` per job."""
        ...

    async def drain(self) -> None:
        """Block until all currently-queued jobs are processed."""
        ...

    async def aclose(self) -> None:
        """Stop workers and release resources."""
        ...
