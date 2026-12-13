-- CheckpointStore persistence (docs/CHECKPOINT_SPEC.md §9).
-- Separate tables from threads/messages: a checkpoint references a thread,
-- it does not live inside it (spec §1.3 — repository vs commit).
CREATE TABLE checkpoints (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'created',
    parent_id TEXT,
    thread_seq INTEGER NOT NULL,
    workspace_json TEXT,
    prompt_hash TEXT,
    created_at INTEGER NOT NULL,
    deleted_at INTEGER
);

CREATE INDEX idx_checkpoints_thread ON checkpoints(thread_id, created_at);

-- Provenance-only artifact references (spec §6): never a restore point.
CREATE TABLE checkpoint_artifacts (
    checkpoint_id TEXT NOT NULL REFERENCES checkpoints(id),
    record_id TEXT,
    artifact_key TEXT,
    version INTEGER,
    location TEXT,
    in_workspace INTEGER
);

CREATE INDEX idx_checkpoint_artifacts ON checkpoint_artifacts(checkpoint_id);
