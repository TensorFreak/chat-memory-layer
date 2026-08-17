# Contributing

This project is meant to be picked up quickly by new teammates. Two conventions
keep it that way — please follow both.

## 1. Docs must stay in sync with the code

Whenever you change behavior, update the docs that describe it **in the same
change**:

- Public API or the `add`/`collect` contract → update [README.md](README.md).
- Config/env variables → update [`.env.example`](.env.example) and the README
  config list.
- Database schema → update [`migrations/`](migrations) **and** the note about
  `EMBEDDING_DIM` matching `VECTOR(...)`.

A change that leaves the docs describing old behavior is not done.

## 2. Log every bug fix

When you fix a bug, add an entry to [FIXED_BUGS_HISTORY.md](FIXED_BUGS_HISTORY.md)
describing the **real root cause** (not just the symptom), so the same class of
bug is easy to recognize next time.

## Architecture in one paragraph

`Memory` (in [`memory.py`](src/user_chat_memory/memory.py)) is a thin facade over
five seams, each behind a `Protocol`: `Embedder`, `Extractor`, `MemoryStore`,
`IngestQueue`, and the pure retrieval functions (BM25 + RRF). Prefer adding a new
implementation behind an existing Protocol over changing the facade.

## Development

```bash
uv sync --extra dev
uv run pytest                 # unit tests, no infra
```

- Keep dependencies light and modules small and single-purpose.
- New retrieval logic should come with a pure unit test (no DB), like
  [`tests/test_fusion.py`](tests/test_fusion.py) and
  [`tests/test_bm25.py`](tests/test_bm25.py).
