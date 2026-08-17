"""Plain data records passed between layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class ExtractedFact:
    """A single durable fact extracted from a user message.

    ``content`` is a self-contained statement, e.g. "User lives in Berlin" or
    "User prefers replies in Python". ``kind`` is an optional coarse label.
    """

    content: str
    kind: str | None = None


@dataclass
class MemoryItem:
    """A stored memory returned by retrieval.

    ``score`` is the fused RRF score, populated by ``collect()``. It is ``None``
    for items that have not been through fusion (e.g. straight from the store).
    """

    id: int
    user_id: str
    content: str
    kind: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    score: float | None = None
