"""The embedding seam.

Any object satisfying this Protocol can be plugged into ``Memory``: OpenAI,
a local vLLM server, a sentence-transformers wrapper, a test stub, etc.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """Turns text into fixed-size float vectors."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts. Order of the output matches the input."""
        ...

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single text."""
        ...
