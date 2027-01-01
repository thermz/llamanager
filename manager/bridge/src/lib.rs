//! Adapter between the llamanager runtime-profile domain (`llamanager-core`) and the
//! agentic engine (`llamanager-agent`) — PLAN-RIGON P2.
//!
//! Responsibility is deliberately narrow: translate a resolved runtime profile/target plus
//! caller options into an [`AgentConfig`], resolve the profile's model alias, expose the
//! shared session directory and describe whether a profile is local or (in future) remote.
//! It holds no state, owns no process, handles no events and contains no UI types. Both the
//! Slint controller and the future `rigon` CLI call these helpers so they cannot drift on
//! dialect, model alias, defaults or session storage.

use std::path::{Path, PathBuf};

use llamanager_agent::{AgentConfig, ApprovalMode, RuntimeDialect, DEFAULT_SYSTEM_PROMPT};
use llamanager_core::adapter::{Adapter, ModelSourceKind};
use llamanager_core::Profile;

/// Whether a runtime profile lives on the local machine or points to a remote endpoint.
/// All current profiles are [`TargetKind::Local`]; remote profiles are a future extension
/// (they will not support `--force-on`/`--stop-after`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetKind {
    Local,
}

impl TargetKind {
    pub fn is_local(self) -> bool {
        matches!(self, Self::Local)
    }
}

/// Options the caller (GUI or CLI) supplies to build an agent configuration.
#[derive(Debug, Clone)]
pub struct AgentOptions {
    pub system_prompt: String,
    pub max_turns: usize,
    pub max_tokens: Option<u64>,
    pub max_depth: usize,
    pub terminal_enabled: bool,
    pub approval_mode: ApprovalMode,
    /// Optional tool allowlist; `None` offers every enabled tool.
    pub enabled_tools: Option<Vec<String>>,
    /// Directory holding optional sub-agent preset JSON files.
    pub presets_dir: PathBuf,
}

impl Default for AgentOptions {
    fn default() -> Self {
        Self {
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            max_turns: 16,
            max_tokens: None,
            max_depth: 1,
            terminal_enabled: false,
            approval_mode: ApprovalMode::Conservative,
            enabled_tools: None,
            presets_dir: PathBuf::from("agents"),
        }
    }
}

/// Session directory inside a llamanager workspace (`<workspace>/agent-sessions`).
pub fn sessions_dir(workspace_root: &Path) -> PathBuf {
    workspace_root.join("agent-sessions")
}

/// Workspace folder holding optional sub-agent presets (`<workspace>/agents`).
pub fn presets_dir(workspace_root: &Path) -> PathBuf {
    workspace_root.join("agents")
}

/// Whether a profile is local (startable/healthy-checked locally) or remote (future).
pub fn target_kind(_profile: &Profile) -> TargetKind {
    TargetKind::Local
}

/// First alias from a llama.cpp `alias` option (`"a,b"` → `a`), trimmed.
pub fn first_alias(value: Option<&serde_json::Value>) -> Option<String> {
    let raw = value?.as_str()?;
    raw.split(',').map(str::trim).find(|p| !p.is_empty()).map(str::to_string)
}

/// Resolves the model identifier a profile sends to its runtime endpoint: Fermion's
/// `served_model_name`, else the first llama.cpp `alias`, else `None` (the agent resolves
/// the first id from `GET /v1/models`).
pub fn model_alias_for_profile(profile: &Profile, adapter: &dyn Adapter) -> Option<String> {
    if adapter.model_source_kind() == ModelSourceKind::FermionModel {
        profile
            .options
            .get("served_model_name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    } else {
        first_alias(profile.options.get("alias"))
    }
}

/// Builds an [`AgentConfig`] from an explicit endpoint and options (no profile lookup).
pub fn agent_config_for_target(
    host: &str,
    port: u16,
    model: Option<String>,
    adapter_id: &str,
    workdir: &Path,
    options: AgentOptions,
) -> AgentConfig {
    AgentConfig {
        host: host.to_string(),
        port,
        model,
        dialect: RuntimeDialect::for_adapter_id(adapter_id),
        workspace: workdir.to_path_buf(),
        system_prompt: options.system_prompt,
        max_turns: options.max_turns,
        max_tokens: options.max_tokens,
        max_depth: options.max_depth,
        terminal_enabled: options.terminal_enabled,
        approval_mode: options.approval_mode,
        enabled_tools: options.enabled_tools,
        presets_dir: options.presets_dir,
    }
}

/// Builds an [`AgentConfig`] for a profile using the endpoint address currently resolved by
/// the runtime layer (host/port of the running/adopted process).
pub fn agent_config_for_profile(
    profile: &Profile,
    adapter: &dyn Adapter,
    host: &str,
    port: u16,
    workdir: &Path,
    options: AgentOptions,
) -> AgentConfig {
    let model = model_alias_for_profile(profile, adapter);
    agent_config_for_target(host, port, model, adapter.id(), workdir, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llamanager_core::adapter::{FermionAdapter, LlamaCppAdapter};

    #[test]
    fn paths_are_workspace_siblings() {
        let root = Path::new("/tmp/ws");
        assert_eq!(sessions_dir(root), root.join("agent-sessions"));
        assert_eq!(presets_dir(root), root.join("agents"));
    }

    #[test]
    fn maps_profile_to_agent_config_with_dialect_and_model() {
        let mut profile = Profile::new("p1", "P1", "b1", "model", "127.0.0.1", 8080);
        profile.options.insert("alias".into(), serde_json::json!("fast,slow"));
        let adapter = LlamaCppAdapter;
        let cfg = agent_config_for_profile(
            &profile,
            &adapter,
            "127.0.0.1",
            9000,
            Path::new("/tmp/work"),
            AgentOptions::default(),
        );
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 9000);
        assert_eq!(cfg.model.as_deref(), Some("fast"));
        assert_eq!(cfg.dialect, RuntimeDialect::LlamaCpp);
        assert_eq!(cfg.workspace, PathBuf::from("/tmp/work"));
        assert_eq!(cfg.max_turns, 16);
        assert!(!cfg.terminal_enabled);
        assert_eq!(cfg.approval_mode, ApprovalMode::Conservative);
    }

    #[test]
    fn fermion_prefers_served_model_name() {
        let mut profile = Profile::new("p1", "P1", "b1", "model", "127.0.0.1", 8080);
        profile.options.insert("served_model_name".into(), serde_json::json!("neutrino-2"));
        profile.options.insert("alias".into(), serde_json::json!("ignored"));
        assert_eq!(
            model_alias_for_profile(&profile, &FermionAdapter).as_deref(),
            Some("neutrino-2")
        );
    }

    #[test]
    fn llama_cpp_uses_llama_dialect() {
        let cfg = agent_config_for_target(
            "127.0.0.1",
            8080,
            Some("m".into()),
            "llama.cpp",
            Path::new("/tmp"),
            AgentOptions::default(),
        );
        assert_eq!(cfg.dialect, RuntimeDialect::LlamaCpp);
        assert_eq!(cfg.model.as_deref(), Some("m"));
    }
}
