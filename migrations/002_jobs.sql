-- Durable ingestion queue, held in Postgres itself (no Redis/Celery needed).
--
-- add() enqueues a row here and returns; background workers claim rows with
-- FOR UPDATE SKIP LOCKED, run extract -> embed -> insert, then delete the row.
-- Jobs survive process restarts and can be drained by several workers/processes.

CREATE TABLE IF NOT EXISTS memory_jobs (
    id         BIGSERIAL PRIMARY KEY,
    user_id    TEXT        NOT NULL,
    message    TEXT        NOT NULL,
    metadata   JSONB       NOT NULL DEFAULT '{}',
    status     TEXT        NOT NULL DEFAULT 'pending',  -- pending | processing | failed
    attempts   INT         NOT NULL DEFAULT 0,
    locked_at  TIMESTAMPTZ,                              -- when a worker claimed it
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The claim query orders by id within (status, locked_at); this index serves it.
CREATE INDEX IF NOT EXISTS memory_jobs_claim_idx
    ON memory_jobs (status, locked_at, id);

-- Idempotency for at-least-once delivery: a job may run more than once (e.g. a
-- worker crashes after writing memories but before deleting its job). A unique
-- key on (user_id, content) lets re-inserts be ignored via ON CONFLICT.
-- md5() keeps the indexed value small regardless of content length.
CREATE UNIQUE INDEX IF NOT EXISTS memories_user_content_uidx
    ON memories (user_id, md5(content));
