"""Facade tests using in-memory fakes (no Postgres, no LLM)."""

import pytest

from user_chat_memory import Memory

from fakes import FakeEmbedder, FakeExtractor, FakeStore

VOCAB = [
    "berlin", "hiking", "mountains", "peanuts", "allergic",
    "python", "concise", "answers", "weekend", "food",
]


async def _build() -> Memory:
    memory = Memory(
        store=FakeStore(),
        embedder=FakeEmbedder(VOCAB),
        extractor=FakeExtractor(),
        candidate_pool=10,
        top_k=3,
    )
    await memory.start()
    return memory


async def test_add_is_fire_and_forget_then_drained():
    memory = await _build()
    # add() returns immediately; the write happens on the background worker.
    await memory.add("u1", "User lives in berlin\nUser loves hiking in the mountains")
    await memory.aclose()  # drains outstanding ingestion jobs

    hits = await memory.collect("u1", "where should we go this weekend in berlin")
    assert any("berlin" in h.content for h in hits)


async def test_collect_returns_relevant_memory_first():
    memory = await _build()
    await memory.add(
        "u1",
        "User is allergic to peanuts\n"
        "User prefers concise answers\n"
        "User loves hiking in the mountains",
    )
    await memory.aclose()  # drain ingestion

    hits = await memory.collect("u1", "what food is the user allergic to")
    assert hits, "expected at least one memory"
    assert "peanuts" in hits[0].content
    assert hits[0].score is not None


async def test_collect_is_user_scoped():
    memory = await _build()
    await memory.add("u1", "User loves hiking")
    await memory.add("u2", "User loves python")
    await memory.aclose()

    hits = await memory.collect("u2", "hiking")
    assert all(h.user_id == "u2" for h in hits)


async def test_collect_empty_when_no_memories():
    memory = await _build()
    hits = await memory.collect("nobody", "anything at all")
    await memory.aclose()
    assert hits == []


async def test_respects_top_k_override():
    memory = await _build()
    await memory.add("u1", "berlin\nhiking\nmountains\npeanuts\npython")
    await memory.aclose()

    hits = await memory.collect("u1", "berlin hiking mountains peanuts python", top_k=2)
    assert len(hits) == 2
