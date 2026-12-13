//! Projection state: keeps the phone-facing `entries` (and the mid-run live
//! buffer) per session, and persists them as a sidecar so a daemon restart
//! keeps tool cards and `sender` labels that core history does not store.
//!
//! Sidecar path: `<data>/entries/<session_id>.json`, atomic write.
//! The sidecar is authoritative when present; otherwise entries are rebuilt
//! from `Thread::messages()`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use astra_model::ChatMessage;
use astra_relay::entries::{Entry, EntryProjector};
use astra_relay::protocol::{agent_event, agent_question};
use astra_runtime::{HubEvent, SessionHub, TicketKind};

/// Mid-run buffer cap (same order as the desktop bridge).
const LIVE_EVENTS_CAP: usize = 800;

#[derive(Debug, Serialize, Deserialize)]
struct Sidecar {
    version: u32,
    entries: Vec<Entry>,
}

#[derive(Default)]
struct LiveBuffer {
    events: Vec<Value>,
    settled: bool,
}

#[derive(Default)]
struct Inner {
    projectors: HashMap<String, EntryProjector>,
    live: HashMap<String, LiveBuffer>,
    dirty: HashSet<String>,
}

pub struct Projections {
    dir: PathBuf,
    inner: Mutex<Inner>,
}

impl Projections {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            inner: Mutex::new(Inner::default()),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Currently projected entries (empty until [`Projections::ensure`] ran).
    pub fn entries(&self, session_id: &str) -> Vec<Entry> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .projectors
            .get(session_id)
            .map(|projector| projector.entries().to_vec())
            .unwrap_or_default()
    }

    /// Ensure a projector exists: sidecar first, otherwise history.
    pub async fn ensure(&self, hub: &SessionHub, session_id: &str) -> Vec<Entry> {
        if let Some(entries) = self.maybe_entries(session_id) {
            return entries;
        }
        let messages = match hub.open(session_id).await {
            Ok(session) => session.messages(),
            Err(error) => {
                tracing::debug!(%error, %session_id, "cannot open session for projection");
                return Vec::new();
            }
        };
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = inner.projectors.get(session_id) {
            return existing.entries().to_vec();
        }
        let projector = match load_sidecar(&self.dir, session_id) {
            Some(entries) => EntryProjector::from_entries(entries),
            None => EntryProjector::from_history(&messages),
        };
        let entries = projector.entries().to_vec();
        inner.projectors.insert(session_id.to_string(), projector);
        entries
    }

    fn maybe_entries(&self, session_id: &str) -> Option<Vec<Entry>> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .projectors
            .get(session_id)
            .map(|projector| projector.entries().to_vec())
    }

    /// Fold one hub event into the projection and the live buffer.
    pub fn apply(&self, event: &HubEvent) {
        let Some(session_id) = event.session_id().map(str::to_string) else {
            return;
        };
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if matches!(event, HubEvent::SessionRemoved { .. }) {
            inner.projectors.remove(&session_id);
            inner.live.remove(&session_id);
            inner.dirty.remove(&session_id);
            let _ = std::fs::remove_file(sidecar_path(&self.dir, &session_id));
            return;
        }

        inner
            .projectors
            .entry(session_id.clone())
            .or_default()
            .apply(event);
        inner.dirty.insert(session_id.clone());

        let live = inner.live.entry(session_id.clone()).or_default();
        match event {
            HubEvent::UserMessage { text, sender, .. } => {
                live.events.clear();
                live.settled = false;
                if live.events.len() < LIVE_EVENTS_CAP {
                    live.events.push(json!({
                        "type": "user_message",
                        "sender": sender,
                        "text": text,
                    }));
                }
            }
            HubEvent::Envelope(envelope) => {
                if live.events.len() < LIVE_EVENTS_CAP {
                    live.events.push(agent_event(envelope));
                }
            }
            HubEvent::TicketCreated { ticket } => {
                if let TicketKind::Question { .. } = &ticket.kind {
                    if let Some(frame) = agent_question(ticket) {
                        if live.events.len() < LIVE_EVENTS_CAP {
                            live.events.push(frame);
                        }
                    }
                }
            }
            HubEvent::RunSettled { .. } => live.settled = true,
            _ => {}
        }
    }

    /// Events of the still-running turn (empty once settled) for `hello.live`.
    pub fn live_events(&self, session_id: &str) -> Vec<Value> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .live
            .get(session_id)
            .filter(|buffer| !buffer.settled)
            .map(|buffer| buffer.events.clone())
            .unwrap_or_default()
    }

    /// Rebuild from persisted history (reconnect / `ResyncRequired`).
    pub fn rebuild(&self, session_id: &str, messages: &[ChatMessage]) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match inner.projectors.get_mut(session_id) {
            Some(projector) => projector.rebuild_from_history(messages),
            None => {
                inner.projectors.insert(
                    session_id.to_string(),
                    EntryProjector::from_history(messages),
                );
            }
        }
        inner.dirty.insert(session_id.to_string());
    }

    /// Write every dirty sidecar (atomic tmp + rename).
    pub fn flush(&self) {
        let dirty: Vec<String> = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner.dirty.drain().collect()
        };
        for session_id in dirty {
            let entries = self.entries(&session_id);
            if let Err(error) = save_sidecar(&self.dir, &session_id, &entries) {
                tracing::warn!(%error, %session_id, "failed to persist entries sidecar");
            }
        }
    }
}

fn sidecar_path(dir: &Path, session_id: &str) -> PathBuf {
    let safe: String = session_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    dir.join(format!("{safe}.json"))
}

fn load_sidecar(dir: &Path, session_id: &str) -> Option<Vec<Entry>> {
    let path = sidecar_path(dir, session_id);
    let text = std::fs::read_to_string(path).ok()?;
    let sidecar: Sidecar = serde_json::from_str(&text).ok()?;
    (!sidecar.entries.is_empty()).then_some(sidecar.entries)
}

fn save_sidecar(dir: &Path, session_id: &str, entries: &[Entry]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = sidecar_path(dir, session_id);
    let text = serde_json::to_string(&Sidecar {
        version: 1,
        entries: entries.to_vec(),
    })
    .map_err(std::io::Error::other)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_events::{Envelope, RunEvent};

    fn user_event(text: &str) -> HubEvent {
        HubEvent::UserMessage {
            session_id: "s1".into(),
            msg_id: "m1".into(),
            text: text.into(),
            sender: Some("iPhone".into()),
        }
    }

    fn envelope(text: &str) -> HubEvent {
        HubEvent::Envelope(Envelope {
            schema_version: 3,
            event_id: "evt_r_1".into(),
            timestamp: 0,
            session_id: "s1".into(),
            run_id: "r1".into(),
            sequence: 1,
            event: RunEvent::MessageDelta { text: text.into() },
        })
    }

    #[test]
    fn sidecar_roundtrip_preserves_entries() {
        let dir = tempfile::tempdir().unwrap();
        let projections = Projections::new(dir.path().join("entries"));
        projections.apply(&user_event("hello"));
        projections.apply(&envelope("world"));
        projections.flush();

        let entries = projections.entries("s1");
        assert_eq!(entries[0].kind, "user");
        assert_eq!(entries[0].sender.as_deref(), Some("iPhone"));
        assert_eq!(entries[1].kind, "assistant");
        assert_eq!(entries[1].text, "world");

        // A fresh instance restores from the sidecar.
        let restored = Projections::new(dir.path().join("entries"));
        let loaded = load_sidecar(restored.dir(), "s1").expect("sidecar");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].sender.as_deref(), Some("iPhone"));
    }

    #[test]
    fn live_buffer_resets_per_turn_and_settles() {
        let dir = tempfile::tempdir().unwrap();
        let projections = Projections::new(dir.path());
        projections.apply(&user_event("first"));
        projections.apply(&envelope("a"));
        assert_eq!(projections.live_events("s1").len(), 2);

        projections.apply(&HubEvent::RunSettled {
            session_id: "s1".into(),
            run_id: Some("r1".into()),
            outcome: astra_runtime::RunOutcome::Cancelled {
                reason: astra_runtime::CancelReason::UserRequested,
            },
        });
        assert!(projections.live_events("s1").is_empty());

        projections.apply(&user_event("second"));
        assert_eq!(projections.live_events("s1").len(), 1, "new turn resets");
    }

    #[test]
    fn session_removal_deletes_the_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let projections = Projections::new(dir.path());
        projections.apply(&user_event("x"));
        projections.flush();
        assert!(sidecar_path(dir.path(), "s1").exists());

        projections.apply(&HubEvent::SessionRemoved {
            session_id: "s1".into(),
        });
        assert!(!sidecar_path(dir.path(), "s1").exists());
    }
}
