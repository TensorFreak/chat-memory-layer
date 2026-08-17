"""The fact-extraction seam.

``add()`` uses an Extractor to turn a raw user message into zero or more durable
facts worth remembering. Swap the default LLM extractor for a rule-based one, a
different model, or a test stub.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import ExtractedFact


@runtime_checkable
class Extractor(Protocol):
    """Extracts durable, self-contained facts from a user message."""

    async def extract(self, message: str) -> list[ExtractedFact]:
        """Return facts worth storing. May return an empty list."""
        ...
