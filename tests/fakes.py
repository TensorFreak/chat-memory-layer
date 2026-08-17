"""In-memory fakes so the facade can be tested without Postgres or an LLM."""

from __future__ import annotations

import re
from typing import Sequence

from user_chat_memory.models import ExtractedFact, MemoryItem

_WORD_RE = re.compile(r"\w+")


class FakeEmbedder:
    """Deterministic bag-of-words embedding over a tiny fixed vocabulary.

    Enough for cosine ordering to be meaningful in tests without any network.
    """

    def __init__(self, vocab: Sequence[str]) -> None:
        self._vocab = list(vocab)

    def _vec(self, text: str) -> list[float]:
        tokens = set(_WORD_RE.findall(text.lower()))
        return [1.0 if w in tokens else 0.0 for w in self._vocab]

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_one(self, text: str) -> list[float]:
        return self._vec(text)


class FakeExtractor:
    """Turns each non-empty line of a message into a fact."""

    async def extract(self, message: str) -> list[ExtractedFact]:
        return [
            ExtractedFact(content=line.strip())
            for line in message.splitlines()
            if line.strip()
        ]


class FakeStore:
    """In-memory store with cosine-distance vector search."""

    def __init__(self) -> None:
        self._rows: list[MemoryItem] = []
        self._vecs: list[list[float]] = []
        self._next_id = 1

    async def add_memories(self, user_id, facts, embeddings, metadata=None) -> None:
        for fact, emb in zip(facts, embeddings):
            self._rows.append(
                MemoryItem(
                    id=self._next_id,
                    user_id=user_id,
                    content=fact.content,
                    kind=fact.kind,
                    metadata=metadata or {},
                )
            )
            self._vecs.append(list(emb))
            self._next_id += 1

    async def vector_search(self, user_id, query_embedding, limit) -> list[MemoryItem]:
        scored = []
        for item, vec in zip(self._rows, self._vecs):
            if item.user_id != user_id:
                continue
            scored.append((_cosine(query_embedding, vec), item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:limit]]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
