//! Conversions from core/draft types to the Slint view structs.

use std::collections::BTreeMap;

use slint::{ModelRc, SharedString, VecModel};

use llamanager_core::adapter::{Adapter, AdapterRegistry, OptionKind, OptionSchema};
use llamanager_core::chat::{ChatMessage, SpeedSource};
use llamanager_core::discovery::{PortConflicts, TemporaryProfile};
use llamanager_core::model::{SystemPrompt, DEFAULT_HOST};
use llamanager_core::port;
use llamanager_core::process::{format_uptime, ProcessState, Supervisor};
use llamanager_core::store::LoadedWorkspace;
use llamanager_core::LocalBackend;

use crate::draft::{model_note_for_backend, OptionDraft};
use crate::{
    BackendRow, ChatBubble, ExtraArgRow, IssueRow, ModelDirRow, OptionRow, ProfileRow, PromptRow,
};

fn s(text: impl Into<String>) -> SharedString {
    SharedString::from(text.into())
}

/// Builds the row model for one option of the schema-driven form.
pub fn option_row(
    schema: &[OptionSchema],
    drafts: &[OptionDraft],
    index: usize,
    adapter: Option<&dyn Adapter>,
) -> OptionRow {
    let opt = &schema[index];
    let draft = &drafts[index];
    let show_group = index == 0 || schema[index - 1].group != opt.group;
    let presets = adapter.map(|a| a.option_presets(opt.key)).unwrap_or(&[]);
    let preset_labels: Vec<SharedString> = presets.iter().map(|(l, _)| s(*l)).collect();
    let preset_values: Vec<SharedString> = presets.iter().map(|(_, v)| s(*v)).collect();

    let (value_text, bool_value, enum_index, enum_values) = match &opt.kind {
        OptionKind::Bool => (String::new(), draft.bool_value, -1, Vec::new()),
        OptionKind::Enum { values, .. } => {
            let idx = values
                .iter()
                .position(|v| *v == draft.enum_value)
                .map(|p| p as i32)
                .unwrap_or(-1);
            (String::new(), false, idx, values.iter().map(|v| s(*v)).collect())
        }
        _ => (draft.raw.clone(), false, -1, Vec::new()),
    };

    let placeholder = match &opt.kind {
        OptionKind::Bool | OptionKind::Enum { .. } => String::new(),
        _ => match opt.default_text() {
            Some(default) => format!("Default: {default}"),
            None => match opt.kind {
                OptionKind::Int { .. } | OptionKind::Float { .. } => {
                    "Engine default (unset)".to_string()
                }
                _ => "Not set (optional)".to_string(),
            },
        },
    };

    let default_text = match (&opt.kind, opt.default_text()) {
        (OptionKind::Bool | OptionKind::Enum { .. }, _) => String::new(),
        (_, Some(default)) => format!("Default: {default} — only written to the profile when set."),
        (_, None) => "No fixed default — the engine decides when unset.".to_string(),
    };

    let error = draft
        .parse_error
        .clone()
        .or_else(|| draft.save_error.clone())
        .unwrap_or_default();

    OptionRow {
        key: s(opt.key),
        label: s(opt.label),
        cli: s(opt.cli),
        group: s(opt.group),
        show_group,
        kind: s(opt.kind.type_name()),
        help: s(opt.help),
        value_text: s(value_text),
        bool_value,
        enum_values: ModelRc::new(VecModel::from(enum_values)),
        enum_index,
        placeholder: s(placeholder),
        is_set: draft.set,
        default_text: s(default_text),
        error: s(error),
        preset_labels: ModelRc::new(VecModel::from(preset_labels)),
        preset_values: ModelRc::new(VecModel::from(preset_values)),
    }
}

/// Builds all option rows for the form.
pub fn option_rows(
    schema: &[OptionSchema],
    drafts: &[OptionDraft],
    adapter: Option<&dyn Adapter>,
) -> Vec<OptionRow> {
    (0..schema.len().min(drafts.len()))
        .map(|i| option_row(schema, drafts, i, adapter))
        .collect()
}

/// Builds the rows of the ordered `extra_args` editor.
pub fn extra_arg_rows(args: &[String], errors: &BTreeMap<usize, String>) -> Vec<ExtraArgRow> {
    args.iter()
        .enumerate()
        .map(|(i, value)| ExtraArgRow {
            index: i as i32,
            value: s(value.clone()),
            error: s(errors.get(&i).cloned().unwrap_or_default()),
        })
        .collect()
}

/// Human readable backend label for dropdowns: `name — engine (version)`.
pub fn backend_label(backend: &LocalBackend, registry: &AdapterRegistry) -> String {
    match registry.get(&backend.adapter) {
        Some(adapter) => format!("{} — {}", backend.name, adapter.label()),
        None => format!("{} — {}", backend.name, backend.adapter),
    }
}

/// Labels for the Local Backend dropdown (same order as `workspace.backends`).
pub fn backend_labels(workspace: &LoadedWorkspace, registry: &AdapterRegistry) -> Vec<SharedString> {
    workspace
        .backends
        .iter()
        .map(|b| s(backend_label(b, registry)))
        .collect()
}

/// Runtime line of a profile row: `PID 123 · up 00:01:23` while a process exists, the error
/// summary in `error` state, empty when stopped.
pub fn runtime_text(supervisor: &Supervisor, profile_id: &str) -> String {
    match supervisor.status(profile_id) {
        Some(status) => match status.state {
            ProcessState::Starting | ProcessState::Running | ProcessState::Stopping => {
                let pid = status.pid.map(|p| p.to_string()).unwrap_or_else(|| "—".to_string());
                let uptime = status.uptime().map(format_uptime).unwrap_or_else(|| "00:00:00".to_string());
                format!("PID {pid} · up {uptime}")
            }
            ProcessState::Error => status
                .error
                .clone()
                .unwrap_or_else(|| "Process error".to_string()),
            ProcessState::Stopped => String::new(),
        },
        None => String::new(),
    }
}

/// One row of the master profile list (SPEC §6.1): name, backend, host:port, process state and
/// PID/uptime (or the error) for active profiles.
pub fn profile_row(
    profile: &llamanager_core::Profile,
    workspace: &LoadedWorkspace,
    supervisor: &Supervisor,
    registry: &AdapterRegistry,
) -> ProfileRow {
    let mut warnings: Vec<String> = Vec::new();
    let status = supervisor.status(&profile.id);
    let state = status.as_ref().map(|st| st.state).unwrap_or(ProcessState::Stopped);
    // While a process exists, its own address is the truth; otherwise show the configured one.
    let (host, port) = match &status {
        Some(st) if state.is_active() => (st.host.clone(), st.port),
        _ => (profile.host.clone(), profile.port),
    };
    let backend_label = match workspace.backend(&profile.backend) {
        Some(backend) => {
            if let Some(health) = workspace.health(&backend.id) {
                if let Some(err) = &health.error {
                    warnings.push(format!(
                        "Local Backend \"{}\" is not usable: {err}",
                        backend.name
                    ));
                } else if let Some(warn) = &health.path_warning {
                    warnings.push(format!(
                        "Local Backend \"{}\": {warn} — configure a directory in Settings → Local Backends.",
                        backend.name
                    ));
                }
            }
            format!("{} · {host}:{port}", backend.name)
        }
        None => {
            warnings.push(format!("Local Backend \"{}\" not found", profile.backend));
            format!("no backend · {host}:{port}")
        }
    };
    let backend_ref = workspace.backend(&profile.backend);
    let (note, level) =
        model_note_for_backend(&profile.model, backend_ref, workspace, registry, &profile.extra_args);
    if level != "none" {
        warnings.push(note);
    }
    ProfileRow {
        id: s(profile.id.clone()),
        name: s(profile.name.clone()),
        subtitle: s(backend_label),
        status: s(state.as_str()),
        runtime: s(runtime_text(supervisor, &profile.id)),
        warning: !warnings.is_empty(),
        warning_text: s(warnings.join("\n")),
        temporary: false,
        conflict: false,
        conflict_text: s(String::new()),
    }
}

/// Human readable `host:port` of a temporary profile (effective address: the running
/// process address while active, the deduced one otherwise).
fn temp_address(temp: &TemporaryProfile, supervisor: &Supervisor) -> (Option<String>, Option<u16>) {
    match supervisor.status(&temp.id) {
        Some(status) if status.state.is_active() => (Some(status.host.clone()), Some(status.port)),
        _ => (temp.host.clone(), temp.port),
    }
}

fn format_address(host: Option<&str>, port: Option<u16>) -> String {
    match (host, port) {
        (Some(h), Some(p)) if !h.is_empty() && p != 0 => format!("{h}:{p}"),
        _ => "address unknown".to_string(),
    }
}

/// Explanation of why a temporary profile is in conflict: the stopped saved profiles that
/// share its normalized `host:port`.
pub fn temp_conflict_text(
    temp: &TemporaryProfile,
    workspace: &LoadedWorkspace,
    supervisor: &Supervisor,
    conflicts: &PortConflicts,
) -> String {
    if !conflicts.temp_ids.contains(&temp.id) {
        return String::new();
    }
    let (host, port) = temp_address(temp, supervisor);
    let (Some(host), Some(port)) = (host, port) else { return String::new() };
    let saved: Vec<String> = workspace
        .profiles
        .iter()
        .filter(|p| conflicts.saved_ids.contains(&p.id))
        .filter(|p| !supervisor.state(&p.id).is_active())
        .filter(|p| port::same_host_port(&host, port, &p.host, p.port))
        .map(|p| format!("saved profile \"{}\" ({}) is not running", p.name, p.id))
        .collect();
    if saved.is_empty() {
        String::new()
    } else {
        format!("Port conflict on {host}:{port} — {}", saved.join("; "))
    }
}

fn temp_row(
    temp: &TemporaryProfile,
    workspace: &LoadedWorkspace,
    supervisor: &Supervisor,
    conflicts: &PortConflicts,
) -> ProfileRow {
    let status = supervisor.status(&temp.id);
    let state = status.as_ref().map(|st| st.state).unwrap_or(ProcessState::Stopped);
    let (host, port) = temp_address(temp, supervisor);
    let backend_label = workspace
        .backend(&temp.backend_id)
        .map(|b| b.name.clone())
        .unwrap_or_else(|| temp.backend_id.clone());
    let address = format_address(host.as_deref(), port);
    let subtitle = if temp.parsed.is_some() {
        format!("{backend_label} · {address} · temporary")
    } else if address == "address unknown" {
        format!("{backend_label} · raw command")
    } else {
        format!("{backend_label} · {address} · raw command")
    };
    let conflict = conflicts.temp_ids.contains(&temp.id);
    let conflict_text = if conflict {
        let saved: Vec<String> = workspace
            .profiles
            .iter()
            .filter(|p| conflicts.saved_ids.contains(&p.id))
            .filter(|p| !supervisor.state(&p.id).is_active())
            .filter(|p| {
                port.is_some_and(|port| {
                    port::same_host_port(host.as_deref().unwrap_or(DEFAULT_HOST), port, &p.host, p.port)
                })
            })
            .map(|p| format!("{} ({}) not running", p.name, p.id))
            .collect();
        if saved.is_empty() {
            format!("Port conflict on {address}")
        } else {
            format!("Port conflict on {address} — {}", saved.join(", "))
        }
    } else {
        String::new()
    };
    ProfileRow {
        id: s(temp.id.clone()),
        name: s(temp.name.clone()),
        subtitle: s(subtitle),
        status: s(state.as_str()),
        runtime: s(runtime_text(supervisor, &temp.id)),
        warning: false,
        warning_text: s(String::new()),
        temporary: true,
        conflict,
        conflict_text: s(conflict_text),
    }
}

/// Rows of the master list: saved profiles first, then temporary profiles ordered by PID.
/// Rows taking part in an IP/port conflict are flagged (`conflict` + explanation).
pub fn profile_rows(
    workspace: &LoadedWorkspace,
    supervisor: &Supervisor,
    temps: &[TemporaryProfile],
    conflicts: &PortConflicts,
    registry: &AdapterRegistry,
) -> Vec<ProfileRow> {
    let mut rows: Vec<ProfileRow> = workspace
        .profiles
        .iter()
        .map(|profile| {
            let mut row = profile_row(profile, workspace, supervisor, registry);
            if conflicts.saved_ids.contains(&profile.id) {
                let users: Vec<String> = temps
                    .iter()
                    .filter(|t| conflicts.temp_ids.contains(&t.id))
                    .filter(|t| {
                        let (host, port) = temp_address(t, supervisor);
                        port.is_some_and(|port| {
                            port::same_host_port(host.as_deref().unwrap_or(DEFAULT_HOST), port, &profile.host, profile.port)
                        })
                    })
                    .map(|t| {
                        let (host, port) = temp_address(t, supervisor);
                        format!("temporary \"{}\" (PID {}) on {}", t.name, t.pid, format_address(host.as_deref(), port))
                    })
                    .collect();
                row.conflict = true;
                row.conflict_text = s(if users.is_empty() {
                    format!("{}:{} is used by a temporary profile", profile.host, profile.port)
                } else {
                    format!("{}:{} used by {}", profile.host, profile.port, users.join(", "))
                });
            }
            row
        })
        .collect();
    let mut temps_sorted: Vec<&TemporaryProfile> = temps.iter().collect();
    temps_sorted.sort_by_key(|t| t.pid);
    rows.extend(temps_sorted.into_iter().map(|t| temp_row(t, workspace, supervisor, conflicts)));
    rows
}

pub fn issue_rows(workspace: &LoadedWorkspace) -> Vec<IssueRow> {
    workspace
        .issues
        .iter()
        .map(|i| IssueRow { text: s(i.text()) })
        .collect()
}

pub fn backend_rows(workspace: &LoadedWorkspace, registry: &AdapterRegistry) -> Vec<BackendRow> {
    workspace
        .backends
        .iter()
        .map(|backend| {
            let health = workspace.health_or_missing(&backend.id);
            let adapter_label = registry
                .get(&backend.adapter)
                .map(|a| a.label())
                .unwrap_or_else(|| backend.adapter.clone());
            let directory = if backend.directory.as_os_str().is_empty() {
                "(PATH)".to_string()
            } else {
                llamanager_core::model::resolve_path(&workspace.root, &backend.directory)
                    .to_string_lossy()
                    .into_owned()
            };
            let mut warning_parts: Vec<String> = Vec::new();
            if let Some(warn) = &health.path_warning {
                warning_parts.push(warn.clone());
            }
            if let Some(warn) = &health.version_warning {
                warning_parts.push(warn.clone());
            }
            let warning_text = warning_parts.join("\n");
            BackendRow {
                id: s(backend.id.clone()),
                name: s(backend.name.clone()),
                adapter: s(adapter_label),
                directory: s(directory),
                ok: health.error.is_none() && health.path_warning.is_none(),
                status: s(health.error.unwrap_or_default()),
                warning: !warning_text.is_empty(),
                warning_text: s(warning_text),
            }
        })
        .collect()
}

pub fn model_dir_rows(workspace: &LoadedWorkspace) -> Vec<ModelDirRow> {
    workspace
        .settings
        .model_directories
        .iter()
        .map(|dir| {
            let resolved = llamanager_core::model::resolve_path(&workspace.root, dir);
            ModelDirRow {
                path: s(dir.to_string_lossy().into_owned()),
                exists: resolved.is_dir(),
            }
        })
        .collect()
}

/// Labels for the quick model picker: index 0 is a placeholder, real models start at 1.
pub const QUICK_MODEL_PLACEHOLDER: &str = "Quick pick from model folders…";

// ---------------------------------------------------------------------------------------
// D4 — system prompt library rows and chat bubbles
// ---------------------------------------------------------------------------------------

/// Single-line preview of a system prompt text for lists (whitespace collapsed, truncated).
pub fn prompt_preview(text: &str) -> String {
    const MAX: usize = 96;
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= MAX {
        return collapsed;
    }
    let mut out: String = collapsed.chars().take(MAX).collect();
    out.push('…');
    out
}

/// Rows of the system prompt library (Settings list / Chat import list). `active_id` marks
/// the prompt imported into the current chat.
pub fn prompt_rows(prompts: &[&SystemPrompt], active_id: Option<&str>) -> Vec<PromptRow> {
    prompts
        .iter()
        .map(|prompt| PromptRow {
            id: s(prompt.id.clone()),
            name: s(prompt.name.clone()),
            tags: s(prompt.tags.join(", ")),
            preview: s(prompt_preview(&prompt.text)),
            text: s(prompt.text.clone()),
            active: active_id == Some(prompt.id.as_str()),
        })
        .collect()
}

/// Meta line shown under an assistant bubble and its kind:
/// `("42.3 tok/s · server timings · 64 tokens · TTFT 120 ms", "server")`,
/// `("41.0 tok/s · estimated · 64 tokens", "estimated")`, `("Generating…", "streaming")`.
/// Client-calculated speeds are always labelled as estimated.
pub fn bubble_meta(message: &ChatMessage) -> (String, &'static str) {
    if message.streaming {
        return ("Generating…".to_string(), "streaming");
    }
    if let Some(stats) = &message.stats {
        let mut parts: Vec<String> = Vec::new();
        if stats.cancelled {
            parts.push("stopped".to_string());
        }
        let kind = match (stats.speed_tps, stats.speed_source) {
            (Some(tps), Some(SpeedSource::Server)) => {
                parts.push(format!("{tps:.1} tok/s · server timings"));
                "server"
            }
            (Some(tps), Some(SpeedSource::Estimated)) => {
                parts.push(format!("{tps:.1} tok/s · estimated (client-side)"));
                "estimated"
            }
            _ => {
                if stats.cancelled {
                    "stopped"
                } else {
                    "none"
                }
            }
        };
        if let Some(tokens) = stats.tokens {
            parts.push(format!("{tokens} tokens"));
        }
        if let Some(ttft) = stats.ttft_ms {
            parts.push(format!("TTFT {:.0} ms", ttft));
        }
        return (parts.join(" · "), kind);
    }
    if let Some(error) = &message.error {
        return (format!("Error: {error}"), "none");
    }
    (String::new(), "none")
}

/// Header label of the collapsible thinking section: `"Thinking · 42 chars"`.
/// Empty when the model produced no thinking text (no section is shown).
pub fn thinking_label(thinking: &str) -> String {
    if thinking.is_empty() {
        return String::new();
    }
    let chars = thinking.chars().count();
    if chars == 1 {
        "Thinking · 1 char".to_string()
    } else {
        format!("Thinking · {chars} chars")
    }
}

/// Converts the in-memory conversation into Slint bubbles (user right, assistant left).
/// Thinking text is exposed separately from the answer text.
pub fn chat_bubbles(messages: &[ChatMessage]) -> Vec<ChatBubble> {
    messages
        .iter()
        .map(|message| {
            let (meta, kind) = if message.role == llamanager_core::chat::Role::Assistant {
                bubble_meta(message)
            } else {
                (String::new(), "none")
            };
            let thinking = if message.role == llamanager_core::chat::Role::Assistant {
                message.thinking.clone()
            } else {
                String::new()
            };
            ChatBubble {
                role: s(message.role.as_str()),
                text: s(message.content.clone()),
                meta: s(meta),
                meta_kind: s(kind),
                thinking_label: s(thinking_label(&thinking)),
                thinking: s(thinking),
                thinking_streaming: message.streaming,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use llamanager_core::adapter::{FermionAdapter, LlamaCppAdapter};
    use llamanager_core::chat::{ChatMessage, ResponseStats, Role};
    use slint::Model;

    #[test]
    fn fermion_ctx_option_row_exposes_presets() {
        let schema = FermionAdapter.option_schema();
        let drafts: Vec<OptionDraft> = schema.iter().map(OptionDraft::default_for).collect();
        let ctx = schema.iter().position(|s| s.key == "ctx").unwrap();
        let row = option_row(schema, &drafts, ctx, Some(&FermionAdapter));
        assert_eq!(row.key, "ctx");
        let labels: Vec<String> = (0..row.preset_labels.row_count())
            .map(|i| row.preset_labels.row_data(i).unwrap().to_string())
            .collect();
        let values: Vec<String> = (0..row.preset_values.row_count())
            .map(|i| row.preset_values.row_data(i).unwrap().to_string())
            .collect();
        assert_eq!(labels, vec!["32K", "65K", "131K"]);
        assert_eq!(values, vec!["32768", "65536", "131072"]);
        let kv = schema.iter().position(|s| s.key == "kv").unwrap();
        let row = option_row(schema, &drafts, kv, Some(&FermionAdapter));
        assert_eq!(row.preset_labels.row_count(), 0);
        // llama.cpp rows have no presets.
        let llama_schema = LlamaCppAdapter.option_schema();
        let llama_drafts: Vec<OptionDraft> = llama_schema.iter().map(OptionDraft::default_for).collect();
        let row = option_row(llama_schema, &llama_drafts, 0, Some(&LlamaCppAdapter));
        assert_eq!(row.preset_labels.row_count(), 0);
    }

    #[test]
    fn prompt_preview_collapses_whitespace_and_truncates() {
        assert_eq!(prompt_preview("  You are\n a  strict\t reviewer. "), "You are a strict reviewer.");
        let long = "word ".repeat(40);
        let preview = prompt_preview(&long);
        assert!(preview.ends_with('…'));
        assert_eq!(preview.chars().count(), 97);
    }

    #[test]
    fn bubble_meta_labels_server_and_estimated_speed() {
        let server = ChatMessage {
            role: Role::Assistant,
            content: "Hello".into(),
            thinking: String::new(),
            stats: Some(ResponseStats {
                speed_tps: Some(42.34),
                speed_source: Some(SpeedSource::Server),
                tokens: Some(12),
                decode_ms: Some(283.0),
                ttft_ms: Some(120.4),
                finish_reason: Some("stop".into()),
                cancelled: false,
            }),
            error: None,
            streaming: false,
        };
        let (meta, kind) = bubble_meta(&server);
        assert_eq!(kind, "server");
        assert_eq!(meta, "42.3 tok/s · server timings · 12 tokens · TTFT 120 ms");

        let estimated = ChatMessage {
            stats: Some(ResponseStats {
                speed_tps: Some(30.0),
                speed_source: Some(SpeedSource::Estimated),
                tokens: Some(6),
                decode_ms: Some(200.0),
                ttft_ms: None,
                finish_reason: None,
                cancelled: true,
            }),
            ..server.clone()
        };
        let (meta, kind) = bubble_meta(&estimated);
        assert_eq!(kind, "estimated");
        assert_eq!(meta, "stopped · 30.0 tok/s · estimated (client-side) · 6 tokens");

        let streaming = ChatMessage { streaming: true, stats: None, ..server.clone() };
        assert_eq!(bubble_meta(&streaming), ("Generating…".to_string(), "streaming"));

        let failed = ChatMessage {
            role: Role::Assistant,
            content: "Partial".into(),
            thinking: String::new(),
            stats: None,
            error: Some("connection lost".into()),
            streaming: false,
        };
        assert_eq!(bubble_meta(&failed), ("Error: connection lost".to_string(), "none"));

        let no_speed = ChatMessage {
            role: Role::Assistant,
            content: "x".into(),
            thinking: String::new(),
            stats: Some(ResponseStats::default()),
            error: None,
            streaming: false,
        };
        assert_eq!(bubble_meta(&no_speed), (String::new(), "none"));

        let user = ChatMessage {
            role: Role::User,
            content: "Hi".into(),
            thinking: String::new(),
            stats: None,
            error: None,
            streaming: false,
        };
        let bubbles = chat_bubbles(&[user, server]);
        assert_eq!(bubbles.len(), 2);
        assert_eq!(bubbles[0].role, "user");
        assert_eq!(bubbles[0].meta, "");
        assert_eq!(bubbles[0].thinking, "");
        assert_eq!(bubbles[0].thinking_label, "");
        assert_eq!(bubbles[1].role, "assistant");
        assert_eq!(bubbles[1].meta_kind, "server");
        assert_eq!(bubbles[1].thinking, "", "no thinking output -> no thinking section");
        assert_eq!(bubbles[1].thinking_label, "");
    }

    #[test]
    fn chat_bubbles_expose_thinking_separately_from_answer() {
        let thinking = ChatMessage {
            role: Role::Assistant,
            content: "42".into(),
            thinking: "Let me think… ✓".into(),
            stats: None,
            error: None,
            streaming: true,
        };
        let bubbles = chat_bubbles(&[thinking]);
        assert_eq!(bubbles.len(), 1);
        assert_eq!(bubbles[0].text, "42", "answer text never includes thinking");
        assert_eq!(bubbles[0].thinking, "Let me think… ✓");
        assert_eq!(bubbles[0].thinking_label, "Thinking · 15 chars");
        assert!(bubbles[0].thinking_streaming);
        assert_eq!(thinking_label(""), "");
        assert_eq!(thinking_label("x"), "Thinking · 1 char");
        assert_eq!(thinking_label("abc"), "Thinking · 3 chars");
    }
}
