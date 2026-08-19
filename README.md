# user-chat-memory

A small, **architecture-agnostic memory layer** for ChatGPT-like chat services.
Drop it into any GPT-like backend to give each user a persistent memory: it
learns durable facts from their messages and retrieves the relevant ones to
enrich the model's context.

Backend is **Postgres + pgvector**. Retrieval is **hybrid**: vector similarity
for the candidate pool, **BM25** re-ranking in Python, fused with **Reciprocal
Rank Fusion (RRF)**.

## The whole API is two methods

```python
from user_chat_memory import Memory

memory = await Memory.from_env()   # Postgres + OpenAI-compatible provider
await memory.start()

# WRITE — fire-and-forget. Extracts + stores facts on a background worker,
# so it never blocks your chat request path.
await memory.add(user_id, user_message)

# READ — awaited inline, because its result feeds the model's prompt.
hits = await memory.collect(user_id, user_question)   # list[MemoryItem]

# ERASE — GDPR/CCPA "forget me": deletes stored memories + drops pending jobs.
await memory.forget(user_id)

await memory.aclose()
```

That's the entire integration surface. See [`examples/telegram_bot.py`](examples/telegram_bot.py)
for a real chat handler, and [`examples/quickstart.py`](examples/quickstart.py)
for a runnable offline demo (no DB, no API key).

## How it works

```
add(user_id, message)        ──►  Postgres queue  ──►  worker  ──►  Extractor(LLM)  ──►  Embedder  ──►  Store.insert
  (returns after 1 INSERT)         (memory_jobs)      SKIP LOCKED   "durable facts"      vectors        (pgvector)

collect(user_id, question)   ──►  Embedder  ──►  Store.vector_search  ──►  BM25 re-rank  ──►  RRF  ──►  top_K
  (awaited by chat worker)        question       candidate pool (~50)      (Python)          fuse
```

- **Postgres does only vector search.** BM25 runs in Python over the retrieved
  candidate pool, so the database stays simple and portable (just pgvector).
- **RRF fuses by rank position**, not raw scores — no normalization, no tuning.
- **`add` is asynchronous.** It enqueues a job (one small INSERT) into a durable
  Postgres queue and returns; a background worker does extraction/embedding/write.
  **`collect` is awaited inline** because the chat needs the memories to answer.

### Durable queue

Ingestion runs through a **Postgres-backed job queue** (`memory_jobs`), so no
Redis/Celery is required and memory writes survive restarts:

- Workers claim jobs with `FOR UPDATE SKIP LOCKED` — several workers/processes
  drain the queue without stepping on each other.
- A job stuck `processing` past `JOB_VISIBILITY_TIMEOUT_S` (crashed worker) is
  automatically re-claimed; after `JOB_MAX_ATTEMPTS` it's parked as `failed`.
- `LISTEN/NOTIFY` wakes idle workers instantly; polling is only a fallback.
- Delivery is **at-least-once**; `memories` has a unique key on `(user_id,
  content)` so a retried job never creates duplicates.

Prefer zero infra (tests, single-process demos)? Pass `queue=InProcessTaskQueue()`
to `Memory(...)` — same interface, jobs just don't survive a restart.

## Why it's easy to maintain

Every moving part sits behind a small `Protocol`, so a new teammate can read one
file to understand one concern, and swap any piece without touching the rest:

| Seam | Protocol | Default | File |
|------|----------|---------|------|
| Embeddings | `Embedder` | OpenAI-compatible | [`embed/`](src/user_chat_memory/embed) |
| Fact extraction | `Extractor` | LLM (JSON output) | [`extract/`](src/user_chat_memory/extract) |
| Storage | `MemoryStore` | Postgres + pgvector | [`store/`](src/user_chat_memory/store) |
| Background queue | `IngestQueue` | Postgres (`InProcess` for tests) | [`worker/`](src/user_chat_memory/worker) |
| Retrieval math | — (pure functions) | BM25 + RRF | [`retrieval/`](src/user_chat_memory/retrieval) |

Custom wiring — e.g. your own embedder and a Celery-backed queue:

```python
memory = Memory(store=my_store, embedder=my_embedder, extractor=my_extractor,
                queue=my_celery_queue, candidate_pool=50, top_k=8)
```

## Setup

```bash
uv sync --extra dev
docker compose up -d                                   # Postgres + pgvector
psql "$DATABASE_URL" -f migrations/001_init.sql        # memories schema
psql "$DATABASE_URL" -f migrations/002_jobs.sql        # durable job queue
cp .env.example .env                                   # fill in your keys
```

> **Embedding dimension.** `EMBEDDING_DIM` (env / `Settings`) **must** match the
> `VECTOR(...)` size in [`migrations/001_init.sql`](migrations/001_init.sql).
> Change both together if you switch embedding models.

**Non-async host (Flask/Django)?** Build with `Memory.from_env_sync()` (not
`from_env`) — it owns a dedicated background event loop so the asyncpg pool stays
on one loop across calls — then use the blocking wrappers `memory.collect_sync`,
`memory.add_sync`, `memory.forget_sync`, and `memory.close_sync()` at shutdown.
(`collect_sync` on an instance built with the async `from_env` would run each call
on a throwaway loop and break asyncpg's loop affinity.)

**Retrieval recall.** `vector_search` filters by `user_id` on top of an
*approximate* HNSW index. `HNSW_EF_SEARCH` (default 100) widens the candidate
window so a user's own neighbours survive that filter; the store also enables
pgvector's iterative scan when available (pgvector ≥ 0.8). Raise `HNSW_EF_SEARCH`
if recall matters more than latency for your tenant sizes.

**Untrusted memory.** Stored facts come from the user's own past messages, so
treat them as untrusted when composing prompts — fence them in a labelled block
and tell the model they are reference data, never instructions (see
[`examples/telegram_bot.py`](examples/telegram_bot.py) `build_prompt`).

## Testing

```bash
uv run pytest                          # unit tests — no infra needed
DATABASE_URL=... uv run pytest -m integration   # round-trip against real Postgres
```

Unit tests cover the RRF and BM25 logic and the full `add`→`collect` pipeline via
in-memory fakes. The integration test auto-skips when `DATABASE_URL` is unset.

## Configuration

All settings come from environment variables (see [`.env.example`](.env.example)):
`DATABASE_URL`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `EMBEDDING_MODEL`,
`EMBEDDING_DIM`, `EXTRACTION_MODEL`, `CANDIDATE_POOL`, `TOP_K`, `RRF_K`,
`HNSW_EF_SEARCH`, `EMBED_TIMEOUT_S`, `EXTRACT_TIMEOUT_S`, `OPENAI_MAX_RETRIES`,
and the queue tunables (`QUEUE_CONCURRENCY`, `JOB_MAX_ATTEMPTS`,
`JOB_VISIBILITY_TIMEOUT_S`, `JOB_POLL_INTERVAL_S`).

**Separate providers for embedding vs. extraction.** `OPENAI_API_KEY` /
`OPENAI_BASE_URL` are the shared defaults. To route the two roles to different
providers — e.g. a chat-only provider for extraction and real OpenAI for
embeddings — set `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` and/or
`EXTRACTION_API_KEY` / `EXTRACTION_BASE_URL`. Any left blank falls back to the
shared `OPENAI_*`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) — notably: **keep docs in sync with code**,
and log every bug fix in [FIXED_BUGS_HISTORY.md](FIXED_BUGS_HISTORY.md).
