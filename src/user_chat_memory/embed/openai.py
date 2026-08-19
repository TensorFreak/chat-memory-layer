"""OpenAI-compatible embedder (works with OpenAI, ai-router, local vLLM, ...)."""

from __future__ import annotations

from typing import Sequence

from openai import AsyncOpenAI

from ..config import Settings


class OpenAIEmbedder:
    """Batched embeddings via any OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        client: AsyncOpenAI,
        model: str = "text-embedding-3-small",
        dim: int = 1536,
    ) -> None:
        self._client = client
        self._model = model
        self._dim = dim

    @classmethod
    def from_settings(cls, settings: Settings) -> "OpenAIEmbedder":
        # Embedding runs on the inline ``collect()`` path, so a tight timeout is
        # what keeps a slow provider from stalling the chat reply (the SDK
        # default is 600s). max_retries caps retry amplification of that stall.
        # Uses the embedding-specific provider, falling back to the shared one.
        client = AsyncOpenAI(
            api_key=settings.embedding_api_key or settings.openai_api_key,
            base_url=settings.embedding_base_url or settings.openai_base_url,
            timeout=settings.embed_timeout_s,
            max_retries=settings.openai_max_retries,
        )
        return cls(client, model=settings.embedding_model, dim=settings.embedding_dim)

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self._client.embeddings.create(
            model=self._model, input=list(texts)
        )
        # The API preserves input order in resp.data, but sort defensively.
        ordered = sorted(resp.data, key=lambda d: d.index)
        return [d.embedding for d in ordered]

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]
