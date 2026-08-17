"""End-to-end test against a real Postgres + pgvector, including the durable queue.

Requires DATABASE_URL and a migrated database (migrations/001_init.sql and
002_jobs.sql). Skips automatically when DATABASE_URL is unset, so the default
`pytest` run stays infra-free. Uses the fake embedder (deterministic, offline)
with the real store + real PostgresTaskQueue, so no LLM/API key is needed.
"""

import uuid

import pytest

from user_chat_memory import Memory
from user_chat_memory.config import Settings
from user_chat_memory.store.postgres import PostgresMemoryStore
from user_chat_memory.worker.postgres import PostgresTaskQueue

from fakes import FakeEmbedder, FakeExtractor

pytestmark = pytest.mark.integration

# The fake embedder's vector must match the migration's VECTOR(1536).
VOCAB = ["berlin", "hiking", "mountains", "peanuts", "allergic", "python"]
_PADDED_VOCAB = VOCAB + [f"_pad{i}" for i in range(1536 - len(VOCAB))]


async def test_add_then_collect_roundtrip_via_postgres_queue(database_url):
    settings = Settings(
        database_url=database_url,
        openai_api_key="",
        embedding_dim=1536,
    )
    store = await PostgresMemoryStore.connect(settings)
    queue = await PostgresTaskQueue.connect(settings)
    user_id = f"test-{uuid.uuid4()}"  # isolate from any existing rows

    memory = Memory(
        store=store,
        embedder=FakeEmbedder(_PADDED_VOCAB),
        extractor=FakeExtractor(),
        queue=queue,
        candidate_pool=20,
        top_k=3,
    )
    await memory.start()
    try:
        # add() only enqueues; the write happens on a background worker.
        await memory.add(
            user_id,
            "User is allergic to peanuts\nUser loves hiking in the mountains",
        )
        await memory.drain()  # wait for the durable queue to be worked off

        hits = await memory.collect(user_id, "what is the user allergic to")
        assert hits
        assert "peanuts" in hits[0].content
        assert hits[0].score is not None
    finally:
        await memory.aclose()  # stops workers, closes queue + store pools


async def test_idempotent_on_duplicate_content(database_url):
    """The unique key makes re-storing the same fact a no-op (at-least-once safe)."""
    settings = Settings(database_url=database_url, openai_api_key="", embedding_dim=1536)
    store = await PostgresMemoryStore.connect(settings)
    user_id = f"test-{uuid.uuid4()}"
    embedder = FakeEmbedder(_PADDED_VOCAB)
    try:
        from user_chat_memory.models import ExtractedFact

        fact = ExtractedFact("User loves hiking")
        vec = await embedder.embed([fact.content])
        await store.add_memories(user_id, [fact], vec)
        await store.add_memories(user_id, [fact], vec)  # duplicate -> ignored

        hits = await store.vector_search(user_id, vec[0], limit=10)
        assert len([h for h in hits if h.content == "User loves hiking"]) == 1
    finally:
        await store.aclose()
