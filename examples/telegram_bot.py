"""Realistic integration: wiring user-chat-memory into an aiogram chat bot.

This mirrors the shape of ../simple-bot/bot.py. It shows the two integration
points and nothing else:

  1. collect() BEFORE calling the LLM — inline, its result feeds the prompt.
  2. add()     AFTER receiving the user's message — fire-and-forget.

Requires DATABASE_URL + an OpenAI-compatible provider in the environment, plus
`aiogram`. Run migrations first:  psql "$DATABASE_URL" -f migrations/001_init.sql
"""

import asyncio
import os

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from openai import AsyncOpenAI

from user_chat_memory import Memory

bot = Bot(token=os.environ["BOT_TOKEN"])
dp = Dispatcher()
llm = AsyncOpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)

# One Memory instance for the whole process (created in main()).
memory: Memory


def build_prompt(question: str, memories) -> str:
    if not memories:
        return question
    facts = "\n".join(f"- {m.content}" for m in memories)
    return (
        "What you remember about this user:\n"
        f"{facts}\n\n"
        f"User message: {question}"
    )


@dp.message(F.text)
async def on_message(message: Message) -> None:
    user_id = str(message.from_user.id)

    # (1) READ — awaited, because the answer depends on it.
    remembered = await memory.collect(user_id, message.text)

    completion = await llm.chat.completions.create(
        model=os.environ.get("CHAT_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": build_prompt(message.text, remembered)}],
    )
    await message.answer(completion.choices[0].message.content)

    # (2) WRITE — fire-and-forget, never blocks the reply above.
    await memory.add(user_id, message.text)


async def main() -> None:
    global memory
    memory = await Memory.from_env()
    await memory.start()
    try:
        await dp.start_polling(bot)
    finally:
        await memory.aclose()


if __name__ == "__main__":
    asyncio.run(main())
