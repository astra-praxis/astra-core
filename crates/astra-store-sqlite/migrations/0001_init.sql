-- Phase 3.3 initial schema (frozen by docs/THREAD_STORE_SQLITE_SPEC.md §四).
-- Thread persistence only: no events / tool calls / permissions / skills /
-- plans — those are Run runtime state, not Thread state.

CREATE TABLE threads (
    id         TEXT PRIMARY KEY,              -- thr_{ms}_{counter} or host-supplied
    title      TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,               -- UNIX millis
    updated_at INTEGER NOT NULL,
    metadata   TEXT NOT NULL DEFAULT '{}'     -- serde_json::Map as full JSON
);

CREATE TABLE messages (
    seq        INTEGER NOT NULL,              -- 1-based monotonic within thread
    thread_id  TEXT NOT NULL,
    id         TEXT PRIMARY KEY,              -- msg_{thread_id}_{seq}
    message    TEXT NOT NULL,                 -- full ChatMessage JSON (role + content)
    created_at INTEGER NOT NULL,
    UNIQUE(thread_id, seq),
    FOREIGN KEY(thread_id) REFERENCES threads(id) ON DELETE CASCADE
);

CREATE INDEX idx_threads_updated ON threads(updated_at DESC, id);
CREATE INDEX idx_messages_thread ON messages(thread_id, seq);
