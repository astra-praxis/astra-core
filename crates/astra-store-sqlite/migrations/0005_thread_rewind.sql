-- ThreadStore v2 rewind support (docs/CHECKPOINT_SPEC.md §4).
-- Explicit per-thread seq high-water mark: rewind_messages_to physically
-- deletes rows, so MAX(seq) can no longer be the seq source without reusing
-- rewound seqs. Backfill existing threads from their current message max.
ALTER TABLE threads ADD COLUMN last_seq INTEGER NOT NULL DEFAULT 0;

UPDATE threads
SET last_seq = COALESCE(
    (SELECT MAX(seq) FROM messages WHERE messages.thread_id = threads.id),
    0
);
