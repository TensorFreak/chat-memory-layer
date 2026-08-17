"""Runnable, offline demo of the memory layer.

No Postgres, no API key: this wires ``Memory`` with tiny in-memory stubs so you
can see the ``add`` -> ``collect`` flow end to end.

    uv run python examples/quickstart.py

In production you'd instead use ``Memory.from_env()`` (Postgres + OpenAI-compatible
provider) — see examples/telegram_bot.py.
"""

import asyncio
import re

from user_chat_memory import Memory
from user_chat_memory.models import ExtractedFact, MemoryItem

VOCAB = [
    "berlin", "hiking", "mountains", "peanuts", "allergic",
    "python", "concise", "weekend", "food", "vegetarian",
]
_WORDS = re.compile(r"\w+")


class StubEmbedder:
    def _vec(self, text: str) -> list[float]:
        toks = set(_WORDS.findall(text.lower()))
        return [1.0 if w in toks else 0.0 for w in VOCAB]

    async def embed(self, texts):
        return [self._vec(t) for t in texts]

    async def embed_one(self, text):
        return self._vec(text)


class StubExtractor:
    """Pretend LLM: one fact per non-empty line."""

    async def extract(self, message: str) -> list[ExtractedFact]:
        return [ExtractedFact(l.strip()) for l in message.splitlines() if l.strip()]


class InMemoryStore:
    def __init__(self):
        self._items: list[tuple[MemoryItem, list[float]]] = []
        self._id = 0

    async def add_memories(self, user_id, facts, embeddings, metadata=None):
        for fact, emb in zip(facts, embeddings):
            self._id += 1
            self._items.append(
                (MemoryItem(self._id, user_id, fact.content, fact.kind), list(emb))
            )

    async def vector_search(self, user_id, query_embedding, limit):
        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = sum(x * x for x in a) ** 0.5
            nb = sum(y * y for y in b) ** 0.5
            return dot / (na * nb) if na and nb else 0.0

        ranked = sorted(
            (it for it in self._items if it[0].user_id == user_id),
            key=lambda it: cos(query_embedding, it[1]),
            reverse=True,
        )
        return [it[0] for it in ranked[:limit]]


async def main():
    memory = Memory(
        store=InMemoryStore(),
        embedder=StubEmbedder(),
        extractor=StubExtractor(),
        top_k=3,
    )
    await memory.start()

    # The chat worker calls add() and moves on — it does not await the write.
    await memory.add(
        "user-42",
        "User is allergic to peanuts\n"
        "User is vegetarian\n"
        "User loves hiking in the mountains near berlin",
    )
    await memory.drain()  # (demo only) wait for the background write to land

    question = "any food restrictions I should know for the weekend?"
    hits = await memory.collect("user-42", question)

    print(f"Q: {question}\n")
    for h in hits:
        print(f"  [{h.score:.4f}] {h.content}")

    await memory.aclose()


if __name__ == "__main__":
    asyncio.run(main())
