-- user-chat-memory schema.
--
-- The library performs only *vector* search in Postgres; BM25 re-ranking happens
-- in Python over the retrieved candidate pool. So this schema stays intentionally
-- small: content, its embedding, and light metadata.
--
-- IMPORTANT: the VECTOR(1536) dimension below MUST match Settings.embedding_dim
-- (env EMBEDDING_DIM). Change both together if you switch embedding models.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memories (
    id         BIGSERIAL PRIMARY KEY,
    user_id    TEXT        NOT NULL,
    content    TEXT        NOT NULL,
    kind       TEXT,                              -- optional taxonomy: fact / preference / ...
    embedding  VECTOR(1536) NOT NULL,
    metadata   JSONB       NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Memories are always queried per user, so filter on user_id first.
CREATE INDEX IF NOT EXISTS memories_user_idx ON memories (user_id);

-- Approximate nearest-neighbour index for cosine distance.
CREATE INDEX IF NOT EXISTS memories_embedding_idx
    ON memories USING hnsw (embedding vector_cosine_ops);
