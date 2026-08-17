"""user-chat-memory: a pluggable memory layer for GPT-like chat services.

Quickstart:

    from user_chat_memory import Memory

    memory = await Memory.from_env()
    await memory.start()
    await memory.add("user-42", "I live in Berlin and love hiking.")
    hits = await memory.collect("user-42", "Where should we go this weekend?")
    await memory.aclose()
"""

from .config import Settings
from .memory import Memory
from .models import ExtractedFact, MemoryItem

__all__ = ["Memory", "MemoryItem", "ExtractedFact", "Settings"]

__version__ = "0.1.0"
