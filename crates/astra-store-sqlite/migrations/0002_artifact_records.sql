-- Phase 4.2 artifact registry schema (frozen by docs/ARTIFACT_SPEC.md §9).
-- Append-only metadata registry: one row per write occurrence, version chain
-- anchored on (thread_id, artifact_key). No thread FK — the registry is
-- decoupled from ThreadStore (ARTIFACT_SPEC §1.8); orphan prevention is the
-- caller's fixed teardown order (Thread::delete, §8.3). No CHECK on status:
-- TEXT values validated by serde at the boundary, future values need no
-- migration. No updated_at: the trait has no update path.

CREATE TABLE artifact_records (
    id           TEXT PRIMARY KEY,             -- art_{ms}_{seq} from Artifact::new
    thread_id    TEXT NOT NULL,
    artifact_key TEXT NOT NULL,                -- logical identity (v1: = location)
    kind         TEXT NOT NULL,                -- ArtifactKind, snake_case
    location     TEXT NOT NULL,                -- current physical location
    metadata     TEXT,                         -- kind-specific JSON
    preview      TEXT,
    version      INTEGER NOT NULL,             -- 1-based per (thread_id, artifact_key)
    previous_id  TEXT,                         -- soft reference to the prior version
    status       TEXT NOT NULL,                -- creating/ready/failed/deleted
    checksum     TEXT,                         -- reserved (§1.5), NULL in v1
    created_at   INTEGER NOT NULL,             -- UNIX millis
    seq          INTEGER NOT NULL,             -- tie-break for list ordering
    UNIQUE(thread_id, artifact_key, version),
    UNIQUE(thread_id, seq)
);

CREATE INDEX idx_artifacts_thread ON artifact_records(thread_id);
CREATE INDEX idx_artifacts_key ON artifact_records(thread_id, artifact_key);
