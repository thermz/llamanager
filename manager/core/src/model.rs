//! Persisted data model (SPEC §5.3): Local Backends, LLM Runtime Profiles and
//! workspace settings.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Version of every persisted JSON schema in v1.
pub const SCHEMA_VERSION: u32 = 1;

/// Default host of a profile (loopback only by default, SPEC §8).
pub const DEFAULT_HOST: &str = "127.0.0.1";

pub fn default_host() -> String {
    DEFAULT_HOST.to_string()
}

/// Resolves `path` against the workspace root unless it is already absolute.
pub fn resolve_path(workspace_root: &Path, path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace_root.join(path)
    }
}

/// A configured local engine instance, stored in `backends/<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalBackend {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    pub adapter: String,
    /// Optional directory containing the runtime executable. Empty/omitted means PATH.
    #[serde(default)]
    pub directory: PathBuf,
}

impl LocalBackend {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        adapter: impl Into<String>,
        directory: impl Into<PathBuf>,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            id: id.into(),
            name: name.into(),
            adapter: adapter.into(),
            directory: directory.into(),
        }
    }
}

/// An LLM Runtime Profile, stored in `profiles/<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    /// Id of the linked Local Backend.
    pub backend: String,
    /// Model source; for llama.cpp the `.gguf` path.
    pub model: String,
    #[serde(default = "default_host")]
    pub host: String,
    pub port: u16,
    /// Adapter option values keyed by schema key. Missing keys mean "engine default".
    #[serde(default)]
    pub options: BTreeMap<String, Value>,
    /// Raw arguments appended verbatim after the generated options.
    #[serde(default, deserialize_with = "deserialize_extra_args")]
    pub extra_args: Vec<String>,
}

/// Accepts either an array of strings or a single string (convenience for hand/agent
/// written files). Always serialized back as an array.
fn deserialize_extra_args<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Raw {
        List(Vec<String>),
        One(String),
    }

    match Raw::deserialize(deserializer)? {
        Raw::List(list) => Ok(list),
        Raw::One(one) => Ok(vec![one]),
    }
}

impl Profile {
    /// Creates a profile with empty options and extra args.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        backend: impl Into<String>,
        model: impl Into<String>,
        host: impl Into<String>,
        port: u16,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            id: id.into(),
            name: name.into(),
            backend: backend.into(),
            model: model.into(),
            host: host.into(),
            port,
            options: BTreeMap::new(),
            extra_args: Vec::new(),
        }
    }
}

/// Reusable system prompt, stored in `system-prompts/<id>.json` (SPEC §5.3).
/// Independent from profiles: the same prompt can be imported into the chat of any profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemPrompt {
    pub schema_version: u32,
    pub id: String,
    pub name: String,
    /// Free-form tags used to filter in the search/import UI.
    #[serde(default)]
    pub tags: Vec<String>,
    pub text: String,
}

impl SystemPrompt {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        tags: Vec<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            id: id.into(),
            name: name.into(),
            tags,
            text: text.into(),
        }
    }
}

/// Portable workspace settings stored in `<workspace>/settings.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceSettings {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub model_directories: Vec<PathBuf>,
    #[serde(default = "default_true")]
    pub watcher_enabled: bool,
}

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

fn default_true() -> bool {
    true
}

impl Default for WorkspaceSettings {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            model_directories: Vec::new(),
            watcher_enabled: true,
        }
    }
}

impl WorkspaceSettings {
    /// Default settings for a workspace: the watcher is enabled and, if the conventional
    /// `<workspace>/models` folder exists, it is proposed as the first model directory.
    pub fn default_for(workspace_root: &Path) -> Self {
        let models = workspace_root.join("models");
        let model_directories = if models.is_dir() { vec![models] } else { Vec::new() };
        Self {
            schema_version: SCHEMA_VERSION,
            model_directories,
            watcher_enabled: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_roundtrip_matches_spec_example() {
        let json = r#"{
          "schema_version": 1,
          "id": "minicpm5-15b-uncensored",
          "name": "MiniCPM5 15B Uncensored",
          "backend": "llama-cpp-1-1-1-dev",
          "model": "/models/minicpm5.gguf",
          "host": "127.0.0.1",
          "port": 8084,
          "options": {
            "alias": "minicpm5-15b-uncensored",
            "ctx_size": 131072,
            "n_gpu_layers": 99,
            "flash_attn": true,
            "jinja": true,
            "reasoning_format": "deepseek",
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20
          },
          "extra_args": []
        }"#;
        let profile: Profile = serde_json::from_str(json).unwrap();
        assert_eq!(profile.schema_version, 1);
        assert_eq!(profile.port, 8084);
        assert_eq!(profile.options["ctx_size"], serde_json::json!(131072));
        let back: Value = serde_json::to_value(&profile).unwrap();
        let original: Value = serde_json::from_str(json).unwrap();
        assert_eq!(back, original);
    }

    #[test]
    fn defaults_apply_for_optional_fields() {
        let json = r#"{
          "schema_version": 1, "id": "p", "name": "P", "backend": "b",
          "model": "m.gguf", "port": 8080
        }"#;
        let profile: Profile = serde_json::from_str(json).unwrap();
        assert_eq!(profile.host, "127.0.0.1");
        assert!(profile.options.is_empty());
        assert!(profile.extra_args.is_empty());
    }

    #[test]
    fn omitted_backend_directory_defaults_to_empty() {
        let json = r#"{
          "schema_version": 1, "id": "b", "name": "B", "adapter": "fermion"
        }"#;
        let backend: LocalBackend = serde_json::from_str(json).unwrap();
        assert!(backend.directory.as_os_str().is_empty());
    }

    #[test]
    fn extra_args_accepts_single_string() {
        let json = r#"{
          "schema_version": 1, "id": "p", "name": "P", "backend": "b",
          "model": "m.gguf", "port": 8080, "extra_args": "--verbose"
        }"#;
        let profile: Profile = serde_json::from_str(json).unwrap();
        assert_eq!(profile.extra_args, vec!["--verbose".to_string()]);
        let back = serde_json::to_value(&profile).unwrap();
        assert_eq!(back["extra_args"], serde_json::json!(["--verbose"]));
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let json = r#"{
          "schema_version": 1, "id": "p", "name": "P", "backend": "b",
          "model": "m.gguf", "port": 8080, "extra-args": []
        }"#;
        let err = serde_json::from_str::<Profile>(json).unwrap_err().to_string();
        assert!(err.contains("unknown field"), "{err}");
    }

    #[test]
    fn port_out_of_range_is_a_parse_error() {
        let json = r#"{
          "schema_version": 1, "id": "p", "name": "P", "backend": "b",
          "model": "m.gguf", "port": 70000
        }"#;
        assert!(serde_json::from_str::<Profile>(json).is_err());
    }

    #[test]
    fn settings_defaults() {
        let s: WorkspaceSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(s, WorkspaceSettings::default());
        assert!(s.watcher_enabled);
        let s: WorkspaceSettings =
            serde_json::from_str(r#"{"watcher_enabled": false, "model_directories": ["/a"]}"#)
                .unwrap();
        assert!(!s.watcher_enabled);
        assert_eq!(s.model_directories, vec![PathBuf::from("/a")]);
        assert_eq!(s.schema_version, 1);
    }

    #[test]
    fn system_prompt_roundtrip_matches_spec_example() {
        let json = r#"{
          "schema_version": 1,
          "id": "strict-code-reviewer",
          "name": "Strict Code Reviewer",
          "tags": ["coding", "review", "english"],
          "text": "You are a strict senior code reviewer. ..."
        }"#;
        let prompt: SystemPrompt = serde_json::from_str(json).unwrap();
        assert_eq!(prompt.schema_version, 1);
        assert_eq!(prompt.id, "strict-code-reviewer");
        assert_eq!(prompt.tags, vec!["coding", "review", "english"]);
        let back: Value = serde_json::to_value(&prompt).unwrap();
        let original: Value = serde_json::from_str(json).unwrap();
        assert_eq!(back, original);
        // Tags default to an empty list; unknown fields are rejected.
        let no_tags: SystemPrompt =
            serde_json::from_str(r#"{"schema_version":1,"id":"p","name":"P","text":"T"}"#).unwrap();
        assert!(no_tags.tags.is_empty());
        assert!(
            serde_json::from_str::<SystemPrompt>(
                r#"{"schema_version":1,"id":"p","name":"P","text":"T","extra":1}"#
            )
            .is_err()
        );
    }

    #[test]
    fn relative_paths_resolve_against_workspace() {
        let root = Path::new("/ws");
        assert_eq!(resolve_path(root, "models/a.gguf"), PathBuf::from("/ws/models/a.gguf"));
        assert_eq!(resolve_path(root, "/abs/a.gguf"), PathBuf::from("/abs/a.gguf"));
    }
}
