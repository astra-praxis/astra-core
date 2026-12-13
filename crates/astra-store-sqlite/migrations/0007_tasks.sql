-- TaskStore persistence (docs/TASK_SPEC.md D5 / §七 Commit 3).
-- Decoupled from threads/messages: a task carries a run_id string, not a
-- thread FK — task history outlives thread deletion. source/handle/result
-- are JSON blobs so the serde shape stays single-sourced in astra-task.
CREATE TABLE tasks (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    source_json TEXT NOT NULL,
    status TEXT NOT NULL,
    handle_json TEXT,
    result_json TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX idx_tasks_updated ON tasks(updated_at);
