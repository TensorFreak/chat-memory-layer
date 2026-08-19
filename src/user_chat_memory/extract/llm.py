"""LLM-based fact extractor (OpenAI-compatible chat completions).

Turns a raw user message into a list of durable, self-contained facts. The model
is asked to return strict JSON; anything it can't parse yields no facts (we never
raise into the background worker over a bad message).
"""

from __future__ import annotations

import json
import logging
from typing import Sequence

from openai import AsyncOpenAI

from ..config import Settings
from ..models import ExtractedFact

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You extract durable, long-term facts about the USER from a single chat message.

Rules:
- Only include information worth remembering across future conversations:
  stable preferences, personal details, goals, constraints, decisions.
- Ignore small talk, one-off questions, and transient state.
- Each fact must be a short, self-contained statement that makes sense on its
  own, phrased in the third person about the user (e.g. "User lives in Berlin",
  "User prefers concise answers", "User is allergic to peanuts").
- If there is nothing worth remembering, return an empty list.

Return ONLY JSON of the form:
{"facts": [{"content": "...", "kind": "preference|profile|goal|constraint|other"}]}
"""


class LLMExtractor:
    """Extracts facts using an OpenAI-compatible chat model."""

    def __init__(self, client: AsyncOpenAI, model: str = "gpt-4o-mini") -> None:
        self._client = client
        self._model = model

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMExtractor":
        # Extraction runs on the background worker, so its timeout can be looser
        # than the embedder's; still bounded so a hung call can't pin a worker.
        # Uses the extraction-specific provider, falling back to the shared one.
        client = AsyncOpenAI(
            api_key=settings.extraction_api_key or settings.openai_api_key,
            base_url=settings.extraction_base_url or settings.openai_base_url,
            timeout=settings.extract_timeout_s,
            max_retries=settings.openai_max_retries,
        )
        return cls(client, model=settings.extraction_model)

    async def extract(self, message: str) -> list[ExtractedFact]:
        if not message or not message.strip():
            return []
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": message},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or "{}"
            return _parse_facts(content)
        except Exception:
            # Extraction is best-effort and runs in the background; never crash
            # the worker over a single bad message.
            logger.exception("fact extraction failed")
            return []


def _parse_facts(content: str) -> list[ExtractedFact]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        logger.warning("extractor returned non-JSON content")
        return []

    raw = data.get("facts", []) if isinstance(data, dict) else []
    facts: list[ExtractedFact] = []
    for item in raw if isinstance(raw, Sequence) else []:
        if isinstance(item, dict):
            text = (item.get("content") or "").strip()
            kind = item.get("kind")
        elif isinstance(item, str):
            text = item.strip()
            kind = None
        else:
            continue
        if text:
            facts.append(ExtractedFact(content=text, kind=kind))
    return facts
