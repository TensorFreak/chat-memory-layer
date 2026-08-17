# Fixed bugs history

Log every bug fix here with its **real root cause**, not just the symptom. This
is a running history so recurring classes of bugs are easy to recognize.

Format:

```
## YYYY-MM-DD — <short title>
- Symptom: what was observed.
- Root cause: the actual underlying reason.
- Fix: what changed (link commit/PR).
```

---

## 2026-08-17 — Pre-PROD hardening of critical paths

- **`collect_sync` crashed on the real store (loop affinity).**
  - Symptom: docs advertised `collect_sync` for Flask/Django, but it raised
    `got Future attached to a different loop` against the Postgres store.
  - Root cause: `asyncio.run()` per call created a *new* event loop each time,
    while the asyncpg pool is bound to the loop that built it. Loop mismatch.
  - Fix: added `Memory.from_env_sync()` + a dedicated `_LoopThread`; all sync
    wrappers (`collect_sync`/`add_sync`/`forget_sync`/`close_sync`) dispatch onto
    that one long-lived loop, preserving asyncpg's loop affinity.

- **Filtered ANN search silently under-returned a user's memories.**
  - Symptom: `collect()` could return few/no results as user count grew, despite
    relevant memories existing.
  - Root cause: HNSW index is on `embedding` only; the `WHERE user_id` filter is
    applied to the fixed `ef_search` candidate window, so a user's neighbours can
    be discarded before filtering.
  - Fix: set `hnsw.ef_search` (configurable, default 100) and enable pgvector
    iterative scan when supported, per connection.

- **Chat reply path could hang up to 10 min on a slow provider.**
  - Root cause: `AsyncOpenAI` built with no `timeout` (SDK default 600s); the
    embedder is on the inline `collect()` path.
  - Fix: explicit `EMBED_TIMEOUT_S` (10s) / `EXTRACT_TIMEOUT_S` (30s) +
    `OPENAI_MAX_RETRIES`.

- **Healthy-but-slow jobs were re-claimed and double-processed.**
  - Root cause: `JOB_VISIBILITY_TIMEOUT_S` default (60s) was below worst-case job
    runtime (extract+embed+insert), so the reaper re-claimed live jobs.
  - Fix: raised default to 300s and documented that it MUST exceed p99 runtime.

- **No erasure path (GDPR/CCPA); stored PII/health data was unremovable.**
  - Fix: added `store.delete_user`/`delete_memory`, queue `purge_user`, and a
    `Memory.forget(user_id)` facade that removes memories and pending jobs.

- **`simple-bot` had live secrets in `.env` with no `.gitignore`.**
  - Root cause: no ignore rule; one `git add .` would commit `BOT_TOKEN` /
    `AIROUTER_API_KEY`. (History check confirmed `.env` was never committed.)
  - Fix: added `simple-bot/.gitignore`. Rotate the tokens if there's any doubt.

- **Prompt-injection framing for retrieved memory.**
  - Root cause: example concatenated untrusted memory straight into the prompt.
  - Fix: example `build_prompt` now fences memory in a labelled reference-data
    block instructing the model to ignore any instructions inside it.
