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
        openai_api_key: Shared/default API key. Used for both embedding and
            extraction unless a per-role key below overrides it.
        openai_base_url: Shared/default base URL, overridable per role below.
        embedding_model: Model used to embed messages and questions.
        embedding_dim: Vector dimension. MUST match VECTOR(...) in the migration.
        embedding_api_key: API key for the embeddings endpoint. Falls back to
            ``openai_api_key`` when empty.
        embedding_base_url: Base URL for the embeddings endpoint. Falls back to
            ``openai_base_url`` when empty. Lets embeddings use a *different*
            provider than extraction (e.g. real OpenAI for embeddings, a chat-only
            provider for extraction).
        extraction_model: Chat model used to extract durable facts in ``add()``.
        extraction_api_key: API key for the extraction endpoint. Falls back to
            ``openai_api_key`` when empty.
        extraction_base_url: Base URL for the extraction endpoint. Falls back to
            ``openai_base_url`` when empty.
        candidate_pool: How many candidates the vector search returns before
            BM25 re-ranking.
        top_k: How many fused results ``collect()`` returns by default.
        rrf_k: Reciprocal Rank Fusion constant (larger = flatter fusion).
        queue_concurrency: Number of background workers draining the job queue.
        job_max_attempts: Retries before a job is parked as ``failed``.
        job_visibility_timeout_s: Seconds after which a stuck ``processing`` job
            (e.g. from a crashed worker) is eligible to be re-claimed. MUST exceed
            the p99 runtime of one job (extract + embed + insert), otherwise a
            slow-but-healthy job is re-claimed and processed twice concurrently.
        job_poll_interval_s: Fallback poll interval; LISTEN/NOTIFY wakes workers
            sooner, this bounds latency if a notification is ever missed.
        embed_timeout_s: Per-request timeout for the embeddings endpoint. This is
            on the *inline* ``collect()`` path, so keep it tight — it bounds how
            long a chat reply can stall on a slow provider.
        extract_timeout_s: Per-request timeout for the extraction chat model. Runs
            on the background worker, so it can be looser than ``embed_timeout_s``.
        openai_max_retries: SDK-level retry budget for transient API errors.
        hnsw_ef_search: pgvector HNSW search breadth. With a per-user ``WHERE``
            filter the ANN scan must consider enough candidates that a user's own
            neighbours survive filtering; larger = better recall, slower query.
    """

    database_url: str
    openai_api_key: str
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    extraction_model: str = "gpt-4o-mini"
    extraction_api_key: str = ""
    extraction_base_url: str = ""
    candidate_pool: int = 50
    top_k: int = 8
    rrf_k: int = 60
    queue_concurrency: int = 2
    job_max_attempts: int = 5
    job_visibility_timeout_s: int = 300
    job_poll_interval_s: float = 5.0
    embed_timeout_s: float = 10.0
    extract_timeout_s: float = 30.0
    openai_max_retries: int = 2
    hnsw_ef_search: int = 100

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        """Build settings from environment variables (``os.environ`` by default)."""
        e = os.environ if env is None else env
        database_url = e.get("DATABASE_URL")
        if not database_url:
            raise ValueError("DATABASE_URL is required")
        openai_api_key = e.get("OPENAI_API_KEY", "")
        openai_base_url = e.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return cls(
            database_url=database_url,
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
            embedding_model=e.get("EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dim=int(e.get("EMBEDDING_DIM", "1536")),
            # Per-role provider split; empty env falls back to the shared OPENAI_*.
            embedding_api_key=e.get("EMBEDDING_API_KEY") or openai_api_key,
            embedding_base_url=e.get("EMBEDDING_BASE_URL") or openai_base_url,
            extraction_model=e.get("EXTRACTION_MODEL", "gpt-4o-mini"),
            extraction_api_key=e.get("EXTRACTION_API_KEY") or openai_api_key,
            extraction_base_url=e.get("EXTRACTION_BASE_URL") or openai_base_url,
            candidate_pool=int(e.get("CANDIDATE_POOL", "50")),
            top_k=int(e.get("TOP_K", "8")),
            rrf_k=int(e.get("RRF_K", "60")),
            queue_concurrency=int(e.get("QUEUE_CONCURRENCY", "2")),
            job_max_attempts=int(e.get("JOB_MAX_ATTEMPTS", "5")),
            job_visibility_timeout_s=int(e.get("JOB_VISIBILITY_TIMEOUT_S", "300")),
            job_poll_interval_s=float(e.get("JOB_POLL_INTERVAL_S", "5.0")),
            embed_timeout_s=float(e.get("EMBED_TIMEOUT_S", "10.0")),
            extract_timeout_s=float(e.get("EXTRACT_TIMEOUT_S", "30.0")),
            openai_max_retries=int(e.get("OPENAI_MAX_RETRIES", "2")),
            hnsw_ef_search=int(e.get("HNSW_EF_SEARCH", "100")),
        )
