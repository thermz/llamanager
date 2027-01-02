//! Agent session domain: schema and file-based persistence (D8 / PLAN-RIGON P1).
//!
//! The agent crate owns *what* a session is (schema, transcript entries, Rig history,
//! title/id rules, rename/delete/load/save). The storage directory is injected by the
//! caller (the bridge supplies `<workspace>/agent-sessions`), so the crate does not know
//! the llamanager workspace layout. Bytes are written with the neutral
//! `llamanager-persist` atomic helper. Corrupt or unknown-schema files are skipped.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rig::conversation::Conversation;
use serde::{Deserialize, Serialize};

use llamanager_persist::write_json_atomic;

/// Schema v2 stores the canonical Rig conversation instead of a bare message list.
pub const AGENT_SESSION_SCHEMA_VERSION: u32 = 2;

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One persisted timeline bubble (mirrors the Slint `AgentBubble` plus ids/scope).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentTranscriptEntry {
    #[serde(default)]
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub thinking_label: String,
    #[serde(default)]
    pub scope: String,
}

/// Complete persisted session file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentSessionFile {
    pub schema_version: u32,
    pub id: String,
    #[serde(default)]
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub profile_id: String,
    #[serde(default)]
    pub profile_name: String,
    #[serde(default)]
    pub adapter_id: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub terminal_enabled: bool,
    #[serde(default = "default_approval_mode")]
    pub approval_mode: String,
    /// Canonical Rig conversation (messages with ids/authors, turn records, asides).
    #[serde(default)]
    pub conversation: Conversation,
    #[serde(default)]
    pub bubbles: Vec<AgentTranscriptEntry>,
}

fn default_approval_mode() -> String {
    "conservative".to_string()
}

/// Lightweight row for the session list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSessionSummary {
    pub id: String,
    pub title: String,
    pub updated_at: u64,
    pub profile_name: String,
    pub model: String,
}

/// Seconds since the Unix epoch (0 if the clock is before it).
pub fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Generates a unique, slug-safe session id.
pub fn new_session_id(dir: &Path) -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    loop {
        let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
        let id = format!("session-{millis}-{n}");
        if !session_path(dir, &id).exists() {
            return id;
        }
    }
}

/// Auto title from the first user prompt (first non-empty line, trimmed, max 60 chars).
pub fn title_from_prompt(prompt: &str) -> String {
    let line = prompt.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("Agent session");
    let mut title: String = line.chars().take(60).collect();
    if line.chars().count() > 60 {
        title.push('…');
    }
    title
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 120
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn session_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.json"))
}

/// Loads every valid session, newest first. Corrupt/unknown-schema files are ignored.
pub fn load_sessions(dir: &Path) -> Vec<AgentSessionFile> {
    let Ok(rd) = fs::read_dir(dir) else { return Vec::new() };
    let mut sessions: Vec<AgentSessionFile> = rd
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                return None;
            }
            let text = fs::read_to_string(&path).ok()?;
            let file: AgentSessionFile = serde_json::from_str(&text).ok()?;
            if file.schema_version != AGENT_SESSION_SCHEMA_VERSION {
                return None;
            }
            if !valid_id(&file.id) {
                return None;
            }
            Some(file)
        })
        .collect();
    sessions.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
    sessions
}

/// Summaries for the UI session list, newest first.
pub fn list_summaries(dir: &Path) -> Vec<AgentSessionSummary> {
    load_sessions(dir)
        .into_iter()
        .map(|s| AgentSessionSummary {
            id: s.id,
            title: if s.title.is_empty() { "Untitled session".to_string() } else { s.title },
            updated_at: s.updated_at,
            profile_name: s.profile_name,
            model: s.model,
        })
        .collect()
}

/// Loads one session file by id.
pub fn load_session(dir: &Path, id: &str) -> Result<AgentSessionFile, String> {
    if !valid_id(id) {
        return Err("invalid session id".to_string());
    }
    let path = session_path(dir, id);
    let text = fs::read_to_string(&path).map_err(|e| format!("cannot read session '{id}': {e}"))?;
    let file: AgentSessionFile =
        serde_json::from_str(&text).map_err(|e| format!("invalid session '{id}': {e}"))?;
    if file.schema_version != AGENT_SESSION_SCHEMA_VERSION {
        return Err(format!("unsupported session schema version {}", file.schema_version));
    }
    Ok(file)
}

/// Writes one session atomically (creates `agent-sessions/` if needed).
pub fn save_session(dir: &Path, file: &AgentSessionFile) -> Result<(), String> {
    if !valid_id(&file.id) {
        return Err("invalid session id".to_string());
    }
    write_json_atomic(&session_path(dir, &file.id), file)
        .map_err(|e| format!("cannot save session '{}': {e}", file.id))
}

/// Deletes a session file. Deleting a missing session is not an error.
pub fn delete_session(dir: &Path, id: &str) -> Result<(), String> {
    if !valid_id(id) {
        return Err("invalid session id".to_string());
    }
    let path = session_path(dir, id);
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("cannot delete session '{id}': {e}")),
    }
}

/// Renames a session (loads, updates the title/updated_at, writes atomically).
pub fn rename_session(dir: &Path, id: &str, title: &str) -> Result<AgentSessionFile, String> {
    let mut file = load_session(dir, id)?;
    file.title = title.trim().chars().take(80).collect();
    file.updated_at = now_secs();
    save_session(dir, &file)?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(id: &str) -> AgentSessionFile {
        AgentSessionFile {
            schema_version: AGENT_SESSION_SCHEMA_VERSION,
            id: id.into(),
            title: "First prompt".into(),
            created_at: 100,
            updated_at: 100,
            profile_id: "p".into(),
            profile_name: "Profile".into(),
            adapter_id: "llama.cpp".into(),
            model: "m".into(),
            system_prompt: "sys".into(),
            terminal_enabled: false,
            approval_mode: "conservative".into(),
            conversation: Conversation::from_messages([rig::completion::Message::user("hi")]),
            bubbles: vec![AgentTranscriptEntry {
                id: String::new(),
                kind: "user".into(),
                title: String::new(),
                text: "hi".into(),
                detail: String::new(),
                summary: String::new(),
                state: "done".into(),
                thinking: String::new(),
                thinking_label: String::new(),
                scope: String::new(),
            }],
        }
    }

    #[test]
    fn save_load_list_rename_delete_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let file = sample("session-1");
        save_session(dir.path(), &file).unwrap();
        let loaded = load_session(dir.path(), "session-1").unwrap();
        assert_eq!(loaded, file);
        let summaries = list_summaries(dir.path());
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].title, "First prompt");
        let renamed = rename_session(dir.path(), "session-1", "  New title  ").unwrap();
        assert_eq!(renamed.title, "New title");
        assert_eq!(load_session(dir.path(), "session-1").unwrap().title, "New title");
        delete_session(dir.path(), "session-1").unwrap();
        assert!(load_sessions(dir.path()).is_empty());
        assert!(delete_session(dir.path(), "session-1").is_ok());
    }

    #[test]
    fn corrupt_and_unknown_schema_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        save_session(dir.path(), &sample("good")).unwrap();
        let sessions = dir.path();
        fs::write(sessions.join("bad.json"), "{not json").unwrap();
        let mut old = sample("old");
        old.schema_version = 99;
        save_session(dir.path(), &old).unwrap();
        let loaded = load_sessions(dir.path());
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "good");
    }

    #[test]
    fn rejects_unsafe_ids_and_never_writes_outside() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load_session(dir.path(), "../x").is_err());
        assert!(save_session(dir.path(), &sample("../x")).is_err());
        assert!(!dir.path().join("x.json").exists());
    }

    #[test]
    fn conversation_ids_and_turns_survive_disk_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let mut conversation = Conversation::new();
        conversation.open_turn();
        conversation.extend([
            rig::completion::Message::user("hello"),
            rig::completion::Message::assistant("hi"),
        ]);
        let answer = conversation.entries().next_back().map(|entry| entry.id);
        conversation.end_turn(rig::conversation::TurnEnd::Answered { answer });
        let ids: Vec<_> = conversation.entries().map(|entry| entry.id).collect();

        let mut file = sample("session-conv");
        file.conversation = conversation.clone();
        save_session(dir.path(), &file).unwrap();
        let loaded = load_session(dir.path(), "session-conv").unwrap();
        assert_eq!(loaded.conversation, conversation);
        assert_eq!(loaded.conversation.entries().map(|e| e.id).collect::<Vec<_>>(), ids);
        assert_eq!(loaded.conversation.turns().count(), 1);
    }

    #[test]
    fn title_is_truncated_to_one_line() {
        let title = title_from_prompt("\n  hello world\nsecond line");
        assert_eq!(title, "hello world");
    }
}
