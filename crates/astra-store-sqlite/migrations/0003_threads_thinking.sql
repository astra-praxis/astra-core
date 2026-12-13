-- Additive ThreadRecord fields: thinking configuration (host can switch it
-- mid-session via Thread::set_thinking; old rows stay NULL = unset, which
-- falls back to the host ThreadConfig default on restore).
-- nullable columns only — no data migration needed.

ALTER TABLE threads ADD COLUMN thinking_enabled INTEGER;
ALTER TABLE threads ADD COLUMN thinking_effort TEXT;
