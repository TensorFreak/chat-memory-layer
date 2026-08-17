"""Runtime configuration, loaded from environment variables.

Kept deliberately dependency-free (a plain dataclass + ``os.environ``) so the
library is easy to read and drop into any host application. See ``.env.example``
for the full list of variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """All tunables for the memory layer.

    Attributes:
        database_url: Postgres DSN (pgvector must be installed).
        openai_api_key: API key for the OpenAI-compatible endpoint.
        openai_base_url: Base URL of the OpenAI-compatible endpoint.
        embedding_model: Model used to embed messages and questions.
        embedding_dim: Vector dimension. MUST match VECTOR(...) in the migration.
        extraction_model: Chat model used to extract durable facts in ``add()``.
        candidate_pool: How many candidates the vector search returns before
            BM25 re-ranking.
        top_k: How many fused results ``collect()`` returns by default.
        rrf_k: Reciprocal Rank Fusion constant (larger = flatter fusion).
        queue_concurrency: Number of background workers draining the job queue.
        job_max_attempts: Retries before a job is parked as ``failed``.
        job_visibility_timeout_s: Seconds after which a stuck ``processing`` job
            (e.g. from a crashed worker) is eligible to be re-claimed.
        job_poll_interval_s: Fallback poll interval; LISTEN/NOTIFY wakes workers
            sooner, this bounds latency if a notification is ever missed.
    """

    database_url: str
    openai_api_key: str
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    extraction_model: str = "gpt-4o-mini"
    candidate_pool: int = 50
    top_k: int = 8
    rrf_k: int = 60
    queue_concurrency: int = 2
    job_max_attempts: int = 5
    job_visibility_timeout_s: int = 60
    job_poll_interval_s: float = 5.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        """Build settings from environment variables (``os.environ`` by default)."""
        e = os.environ if env is None else env
        database_url = e.get("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL is required")
        return cls(
            database_url=database_url,
            openai_api_key=e.get("OPENAI_API_KEY", ""),
            openai_base_url=e.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            embedding_model=e.get("EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dim=int(e.get("EMBEDDING_DIM", "1536")),
            extraction_model=e.get("EXTRACTION_MODEL", "gpt-4o-mini"),
            candidate_pool=int(e.get("CANDIDATE_POOL", "50")),
            top_k=int(e.get("TOP_K", "8")),
            rrf_k=int(e.get("RRF_K", "60")),
            queue_concurrency=int(e.get("QUEUE_CONCURRENCY", "2")),
            job_max_attempts=int(e.get("JOB_MAX_ATTEMPTS", "5")),
            job_visibility_timeout_s=int(e.get("JOB_VISIBILITY_TIMEOUT_S", "60")),
            job_poll_interval_s=float(e.get("JOB_POLL_INTERVAL_S", "5.0")),
        )
