//! UI-side draft state for the profile editor and the Local Backend editor.
//!
//! Kept free of Slint types so it can be unit-tested with plain `cargo test`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use llamanager_core::adapter::fermion;
use llamanager_core::adapter::{
    format_float, AdapterRegistry, DefaultValue, ModelSourceKind, OptionKind, OptionSchema,
    OptionValue,
};
use llamanager_core::discovery::TemporaryProfile;
use llamanager_core::model::{resolve_path, Profile, SystemPrompt, DEFAULT_HOST, SCHEMA_VERSION};
use llamanager_core::models_scan::validate_mlx_snapshot;
use llamanager_core::slug::{slugify, unique_id};
use llamanager_core::store::{validate_backend, LoadedWorkspace};
use llamanager_core::validation::{validate_host, ValidationIssue};
use llamanager_core::LocalBackend;
use serde_json::Value;

/// Turns a validation message ("must be an integer") into a UI sentence
/// ("Must be an integer.").
pub fn sentence(message: &str) -> String {
    let mut chars = message.chars();
    let mut out: String = match chars.next() {
        Some(first) => first.to_uppercase().collect(),
        None => return String::new(),
    };
    out.push_str(chars.as_str());
    if !out.ends_with(['.', '!', '?']) {
        out.push('.');
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftMode {
    New,
    Existing,
}

/// Editable state of a single schema option.
#[derive(Debug, Clone, PartialEq)]
pub struct OptionDraft {
    /// Whether the key is written to the profile JSON (and emitted on the command line).
    pub set: bool,
    /// Raw text for number/string options.
    pub raw: String,
    /// Effective toggle state for boolean options.
    pub bool_value: bool,
    /// Effective selection for enum options.
    pub enum_value: String,
    /// Parsed JSON value for number/string options (valid only when `set` and no parse error).
    pub parsed: Option<Value>,
    /// Live parse/range error for number/string options (UI sentence).
    pub parse_error: Option<String>,
    /// Error reported by the last save validation attempt.
    pub save_error: Option<String>,
}

impl OptionDraft {
    /// Default (unset) state for an option.
    pub fn default_for(schema: &OptionSchema) -> Self {
        let mut draft = Self {
            set: false,
            raw: String::new(),
            bool_value: false,
            enum_value: String::new(),
            parsed: None,
            parse_error: None,
            save_error: None,
        };
        match schema.kind {
            OptionKind::Bool => {
                draft.bool_value = matches!(schema.default, Some(DefaultValue::Bool(true)));
            }
            OptionKind::Enum { values, .. } => {
                draft.enum_value = match schema.default {
                    Some(DefaultValue::Str(s)) => s.to_string(),
                    _ => values.first().map(|v| v.to_string()).unwrap_or_default(),
                };
            }
            _ => {}
        }
        draft
    }

    /// Builds an explicit (set) option state from a JSON value of a loaded profile.
    pub fn from_value(schema: &OptionSchema, value: &Value) -> Result<Self, String> {
        let coerced = schema.coerce(value)?;
        let mut draft = Self::default_for(schema);
        draft.set = true;
        match coerced {
            OptionValue::Bool(b) => draft.bool_value = b,
            OptionValue::Int(i) => {
                draft.raw = i.to_string();
                draft.parsed = Some(Value::from(i));
            }
            OptionValue::Float(f) => {
                draft.raw = format_float(f);
                draft.parsed = Some(OptionValue::Float(f).to_json());
            }
            OptionValue::Str(s) => match schema.kind {
                OptionKind::Enum { .. } => draft.enum_value = s,
                _ => {
                    draft.raw = s.clone();
                    draft.parsed = Some(Value::String(s));
                }
            },
        }
        Ok(draft)
    }

    /// JSON value to persist, or `None` when the option stays unset/invalid.
    pub fn value(&self, schema: &OptionSchema) -> Option<Value> {
        if !self.set {
            return None;
        }
        match schema.kind {
            OptionKind::Bool => Some(Value::Bool(self.bool_value)),
            OptionKind::Enum { .. } => Some(Value::String(self.enum_value.clone())),
            _ => self.parsed.clone(),
        }
    }

    /// User typed in the text field of a number/string option.
    pub fn set_raw(&mut self, schema: &OptionSchema, text: &str) {
        self.raw = text.to_string();
        self.save_error = None;
        if text.trim().is_empty() {
            self.set = false;
            self.parsed = None;
            self.parse_error = None;
            return;
        }
        self.set = true;
        match schema.parse_text(text) {
            Ok(value) => {
                self.parsed = Some(value.to_json());
                self.parse_error = None;
            }
            Err(message) => {
                self.parsed = None;
                self.parse_error = Some(sentence(&message));
            }
        }
    }

    /// User toggled a boolean option.
    pub fn toggle_bool(&mut self, schema: &OptionSchema, value: bool) {
        self.bool_value = value;
        self.save_error = None;
        let default = matches!(schema.default, Some(DefaultValue::Bool(true)));
        // Returning to the default drops the key again, keeping the JSON minimal.
        self.set = value != default;
    }

    /// User clicked an enum chip.
    pub fn select_enum(&mut self, schema: &OptionSchema, index: usize) {
        let OptionKind::Enum { values, .. } = schema.kind else {
            return;
        };
        let Some(value) = values.get(index) else {
            return;
        };
        self.enum_value = (*value).to_string();
        self.save_error = None;
        let default = match schema.default {
            Some(DefaultValue::Str(s)) => s,
            _ => "",
        };
        self.set = *value != default;
    }

    /// Resets the option to "not set" (engine default).
    pub fn reset(&mut self, schema: &OptionSchema) {
        *self = Self::default_for(schema);
    }
}

/// Draft of a profile being edited (new or existing).
#[derive(Debug, Clone)]
pub struct ProfileDraft {
    pub mode: DraftMode,
    /// Existing profile id (`None` for new drafts: the id is generated from the name on save).
    pub id: Option<String>,
    pub name: String,
    /// Id of the selected Local Backend (`None` when there are no backends).
    pub backend_id: Option<String>,
    pub model: String,
    pub host: String,
    pub port_text: String,
    /// One entry per option of the selected backend adapter's schema.
    pub options: Vec<OptionDraft>,
    pub extra_args: Vec<String>,
    pub dirty: bool,
    /// Field errors from the last save attempt (`name`, `backend`, `model`, `host`, `port`, ...).
    pub field_errors: BTreeMap<String, String>,
    /// Per extra-argument errors (`extra_args[i]`), keyed by argument index.
    pub extra_arg_errors: BTreeMap<usize, String>,
    /// General save error (non field specific).
    pub save_error: String,
}

/// Chooses the default port for a new profile: the lowest port >= 8080 not used by any
/// saved profile (wrapping around 65535).
pub fn next_free_port(profiles: &[Profile]) -> u16 {
    let used: Vec<u16> = profiles.iter().map(|p| p.port).collect();
    let mut port: u32 = 8080;
    while port <= 65535 {
        if !used.contains(&(port as u16)) {
            return port as u16;
        }
        port += 1;
    }
    8080
}

/// Schema of the adapter linked to `backend_id` in the workspace.
pub fn schema_for_backend(
    backend_id: Option<&str>,
    workspace: &LoadedWorkspace,
    registry: &AdapterRegistry,
) -> Option<&'static [OptionSchema]> {
    let backend = workspace.backends.iter().find(|b| Some(b.id.as_str()) == backend_id)?;
    registry.get(&backend.adapter).map(|a| a.option_schema())
}

impl ProfileDraft {
    /// A fresh, clean new-profile draft (first backend selected when available).
    pub fn new(workspace: &LoadedWorkspace, registry: &AdapterRegistry) -> Self {
        let backend_id = workspace.backends.first().map(|b| b.id.clone());
        let schema = schema_for_backend(backend_id.as_deref(), workspace, registry).unwrap_or(&[]);
        Self {
            mode: DraftMode::New,
            id: None,
            name: String::new(),
            backend_id,
            model: String::new(),
            host: DEFAULT_HOST.to_string(),
            port_text: next_free_port(&workspace.profiles).to_string(),
            options: schema.iter().map(OptionDraft::default_for).collect(),
            extra_args: Vec::new(),
            dirty: false,
            field_errors: BTreeMap::new(),
            extra_arg_errors: BTreeMap::new(),
            save_error: String::new(),
        }
    }

    /// Draft loaded from a saved profile.
    pub fn from_profile(profile: &Profile, workspace: &LoadedWorkspace, registry: &AdapterRegistry) -> Self {
        let schema = schema_for_backend(Some(&profile.backend), workspace, registry).unwrap_or(&[]);
        let options = schema
            .iter()
            .map(|s| match profile.options.get(s.key) {
                Some(value) => OptionDraft::from_value(s, value).unwrap_or_else(|message| {
                    let mut draft = OptionDraft::default_for(s);
                    draft.set = true;
                    draft.raw = value.to_string();
                    draft.parse_error = Some(sentence(&message));
                    draft
                }),
                None => OptionDraft::default_for(s),
            })
            .collect();
        Self {
            mode: DraftMode::Existing,
            id: Some(profile.id.clone()),
            name: profile.name.clone(),
            backend_id: Some(profile.backend.clone()),
            model: profile.model.clone(),
            host: profile.host.clone(),
            port_text: profile.port.to_string(),
            options,
            extra_args: profile.extra_args.clone(),
            dirty: false,
            field_errors: BTreeMap::new(),
            extra_arg_errors: BTreeMap::new(),
            save_error: String::new(),
        }
    }

    /// Draft for registering a temporary profile (D3): a NEW, dirty draft pre-filled with the
    /// fields deduced from the running process (name from alias/model, backend, canonical
    /// model path, normalized host, port, non-default options, extra args). The id is
    /// generated from the name on save; nothing is written until the user saves. Returns
    /// `None` when the process command line is unparseable (temporary profile not registerable).
    pub fn from_temporary_profile(
        temp: &TemporaryProfile,
        workspace: &LoadedWorkspace,
        registry: &AdapterRegistry,
    ) -> Option<Self> {
        let parts = temp.to_profile_parts()?;
        let backend_id = Some(temp.backend_id.clone())
            .filter(|id| workspace.backends.iter().any(|b| &b.id == id))
            .or_else(|| workspace.backends.first().map(|b| b.id.clone()));
        let schema = schema_for_backend(backend_id.as_deref(), workspace, registry).unwrap_or(&[]);
        let options = schema
            .iter()
            .map(|s| match parts.options.get(s.key) {
                // Values the schema cannot express (e.g. `-ngl all`) stay unset.
                Some(value) => OptionDraft::from_value(s, value).unwrap_or_else(|_| OptionDraft::default_for(s)),
                None => OptionDraft::default_for(s),
            })
            .collect();
        let name = parts.name.trim().to_string();
        let name = if name.is_empty() { "External profile".to_string() } else { name };
        Some(Self {
            mode: DraftMode::New,
            id: None,
            name,
            backend_id,
            model: parts.model,
            host: parts.host,
            port_text: parts.port.to_string(),
            options,
            extra_args: parts.extra_args,
            dirty: true,
            field_errors: BTreeMap::new(),
            extra_arg_errors: BTreeMap::new(),
            save_error: String::new(),
        })
    }

    /// Replaces the option drafts with the given schema, preserving values of options whose
    /// key exists in both the old and the new schema.
    pub fn set_schema(
        &mut self,
        old_schema: &[OptionSchema],
        new_schema: &[OptionSchema],
    ) {
        let old: Vec<(&'static str, OptionDraft)> = old_schema
            .iter()
            .zip(self.options.drain(..))
            .map(|(s, d)| (s.key, d))
            .collect();
        self.options = new_schema
            .iter()
            .map(|s| {
                old.iter()
                    .find(|(k, _)| *k == s.key)
                    .map(|(_, d)| {
                        let mut carried = d.clone();
                        carried.save_error = None;
                        carried
                    })
                    .unwrap_or_else(|| OptionDraft::default_for(s))
            })
            .collect();
    }

    /// Parsed port, if the text is a valid TCP port (1–65535).
    pub fn port(&self) -> Option<u16> {
        match self.port_text.trim().parse::<u16>() {
            Ok(p) if p >= 1 => Some(p),
            _ => None,
        }
    }

    /// Options map to persist (only set options with valid values).
    pub fn options_map(&self, schema: &[OptionSchema]) -> BTreeMap<String, Value> {
        let mut map = BTreeMap::new();
        for (s, d) in schema.iter().zip(self.options.iter()) {
            if let Some(value) = d.value(s) {
                map.insert(s.key.to_string(), value);
            }
        }
        map
    }

    /// Builds a `Profile` for validation or saving. Fails when the port is not a valid number.
    pub fn to_profile(&self, id: String, schema: &[OptionSchema]) -> Result<Profile, String> {
        let port = self
            .port()
            .ok_or_else(|| "Port must be a number between 1 and 65535.".to_string())?;
        Ok(Profile {
            schema_version: SCHEMA_VERSION,
            id,
            name: self.name.trim().to_string(),
            backend: self.backend_id.clone().unwrap_or_default(),
            model: self.model.trim().to_string(),
            host: self.host.trim().to_string(),
            port,
            options: self.options_map(schema),
            extra_args: self.extra_args.clone(),
        })
    }

    /// Id to use when saving this draft.
    pub fn resolved_id(&self, workspace: &LoadedWorkspace) -> String {
        match (&self.mode, &self.id) {
            (DraftMode::Existing, Some(id)) => id.clone(),
            _ => {
                let taken = |candidate: &str| workspace.profiles.iter().any(|p| p.id == candidate);
                unique_id(&slugify(&self.name), taken)
            }
        }
    }

    /// Marks the draft dirty and clears the previously reported general save error.
    pub fn touch(&mut self) {
        self.dirty = true;
        self.save_error.clear();
    }

    /// Clears all errors reported by a save attempt.
    pub fn clear_errors(&mut self) {
        self.field_errors.clear();
        self.extra_arg_errors.clear();
        self.save_error.clear();
        for option in &mut self.options {
            option.save_error = None;
        }
    }
}

/// Live validation of the draft against the current workspace.
///
/// Error fields follow the UI convention: `name`, `backend`, `model`, `host`, `port`,
/// `options.<key>`, `extra_args[i]`, `extra_args`.
pub fn validate_draft(
    draft: &ProfileDraft,
    workspace: &LoadedWorkspace,
    registry: &AdapterRegistry,
) -> Vec<ValidationIssue> {
    let mut issues: Vec<ValidationIssue> = Vec::new();

    if draft.name.trim().is_empty() {
        issues.push(ValidationIssue::error("name", "Name is required."));
    }

    let backend = draft
        .backend_id
        .as_deref()
        .and_then(|id| workspace.backends.iter().find(|b| b.id == id));
    match backend {
        None => {
            let message = match &draft.backend_id {
                Some(id) => format!("Local Backend \"{id}\" was not found."),
                None => "Select a Local Backend.".to_string(),
            };
            issues.push(ValidationIssue::error("backend", message));
        }
        Some(b) => {
            if let Some(health) = workspace.health(&b.id) {
                if let Some(err) = &health.error {
                    issues.push(ValidationIssue::warning(
                        "backend",
                        format!("{} — fix it in Settings.", err),
                    ));
                } else if let Some(warn) = &health.path_warning {
                    issues.push(ValidationIssue::warning(
                        "backend",
                        format!("{warn} — configure a directory in Settings → Local Backends."),
                    ));
                }
            }
        }
    }

    if let Err(message) = validate_host(draft.host.trim()) {
        issues.push(ValidationIssue::error("host", message));
    }
    if draft.port().is_none() {
        issues.push(ValidationIssue::error("port", "Port must be a number between 1 and 65535."));
    }

    let schema = schema_for_backend(draft.backend_id.as_deref(), workspace, registry).unwrap_or(&[]);
    if draft.options.len() != schema.len() {
        issues.push(ValidationIssue::error(
            "options",
            "The options form is out of sync with the adapter schema. Re-select the Local Backend.",
        ));
    } else {
        for (s, d) in schema.iter().zip(draft.options.iter()) {
            if let Some(err) = &d.parse_error {
                issues.push(ValidationIssue::error(format!("options.{}", s.key), err.clone()));
            } else if let Some(err) = &d.save_error {
                issues.push(ValidationIssue::error(format!("options.{}", s.key), err.clone()));
            }
        }
    }

    let mut extra_ok = true;
    for (i, arg) in draft.extra_args.iter().enumerate() {
        if arg.trim().is_empty() {
            issues.push(ValidationIssue::error(
                format!("extra_args[{i}]"),
                "Argument must not be empty.",
            ));
            extra_ok = false;
        } else if arg.contains('\0') {
            issues.push(ValidationIssue::error(
                format!("extra_args[{i}]"),
                "Argument must not contain NUL characters.",
            ));
            extra_ok = false;
        }
    }
    let _ = extra_ok;

    if draft.model.trim().is_empty() {
        issues.push(ValidationIssue::error("model", "Model is required."));
    } else if draft.model != draft.model.trim() {
        issues.push(ValidationIssue::error(
            "model",
            "Model path must not start or end with whitespace.",
        ));
    }

    if let (Some(backend), Some(adapter)) = (backend, backend.and_then(|b| registry.get(&b.adapter))) {
        if let Ok(profile) = draft.to_profile("draft".to_string(), schema) {
            issues.extend(adapter.validate_profile(&profile, backend, &workspace.root));
        }
    }
    issues
}

/// Live note shown under the model field (warning/error), independent of save attempts.
/// Returns `(text, level)` with level `"none" | "warning" | "error"`.
pub fn model_note(
    draft: &ProfileDraft,
    workspace: &LoadedWorkspace,
    registry: &AdapterRegistry,
) -> (String, &'static str) {
    let backend = draft
        .backend_id
        .as_deref()
        .and_then(|id| workspace.backend(id));
    model_note_for_backend(
        &draft.model,
        backend,
        workspace,
        registry,
        &draft.extra_args,
    )
}

/// Runtime-aware model note for the profile editor/list.
pub fn model_note_for_backend(
    model: &str,
    backend: Option<&LocalBackend>,
    workspace: &LoadedWorkspace,
    registry: &AdapterRegistry,
    extra_args: &[String],
) -> (String, &'static str) {
    let model = model.trim();
    if model.is_empty() {
        return (String::new(), "none");
    }
    let adapter = backend.and_then(|b| registry.get(&b.adapter));
    if adapter.is_some_and(|a| a.model_source_kind() == ModelSourceKind::FermionModel) {
        return fermion_model_note(model, &workspace.root, extra_args);
    }
    if adapter.is_some_and(|a| a.model_source_kind() == ModelSourceKind::MlxSnapshot) {
        let resolved = resolve_path(&workspace.root, model);
        return match fs::metadata(&resolved) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
                format!(
                    "MLX model snapshot folder does not exist yet — it is required when the profile is started: {}",
                    resolved.display()
                ),
                "warning",
            ),
            Err(e) => (
                format!("Cannot access MLX model folder {}: {e}", resolved.display()),
                "error",
            ),
            Ok(_) => match validate_mlx_snapshot(&resolved) {
                Ok(()) => (String::new(), "none"),
                Err(message) => (message, "error"),
            },
        };
    }
    let resolved = resolve_path(&workspace.root, model);
    match fs::metadata(&resolved) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
            "Model file does not exist yet — it is required when the profile is started.".to_string(),
            "warning",
        ),
        Err(e) => (format!("Cannot access model file {}: {e}", resolved.display()), "error"),
        Ok(meta) if meta.is_dir() => (
            format!("Model path is a directory, expected a .gguf file: {}", resolved.display()),
            "error",
        ),
        Ok(_) => {
            let is_gguf = resolved
                .extension()
                .map(|e| e.to_string_lossy().eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
            if is_gguf {
                (String::new(), "none")
            } else {
                (format!("Model file must have the .gguf extension: {}", resolved.display()), "error")
            }
        }
    }
}

/// Model note for a Fermion profile: catalog aliases must be downloaded locally; local model
/// paths must exist and be a supported Fermion model source.
pub fn fermion_model_note(
    model: &str,
    workspace_root: &Path,
    extra_args: &[String],
) -> (String, &'static str) {
    if model.is_empty() {
        return (String::new(), "none");
    }
    if let Some(alias) = fermion::canonical_model_alias(model) {
        if fermion::is_model_downloaded(alias) {
            return (String::new(), "none");
        }
        let display = fermion::model_display_name(alias).unwrap_or(alias);
        return (
            format!(
                "Fermion model \"{display}\" ({alias}) is not downloaded locally — download it with Fermion outside the app or choose a local model path. The app does not download models."
            ),
            "error",
        );
    }
    let resolved = resolve_path(workspace_root, model);
    match fs::metadata(&resolved) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
            format!(
                "Model path does not exist — it is required when the profile is started (the app does not download models): {}",
                resolved.display()
            ),
            "error",
        ),
        Err(e) => (format!("Cannot access model path {}: {e}", resolved.display()), "error"),
        Ok(meta) if meta.is_dir() => (String::new(), "none"),
        Ok(_) => {
            let ext = resolved
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            match ext.as_str() {
                "bin" | "weights" => (String::new(), "none"),
                "gguf" => {
                    if extra_args
                        .iter()
                        .any(|a| a == "--allow-legacy-gguf" || a.starts_with("--allow-legacy-gguf="))
                    {
                        (String::new(), "none")
                    } else {
                        (
                            format!(
                                "Legacy .gguf is not a general Fermion model source; add --allow-legacy-gguf to extra_args to opt in: {}",
                                resolved.display()
                            ),
                            "error",
                        )
                    }
                }
                _ => (
                    format!(
                        "Unsupported Fermion model file (expected a local model directory, TRTC .bin container or .weights file): {}",
                        resolved.display()
                    ),
                    "error",
                ),
            }
        }
    }
}

/// Draft of a Local Backend being created or edited in the settings dialog.
#[derive(Debug, Clone)]
pub struct BackendDraft {
    /// Id of the backend being edited (`None` for new backends).
    pub original_id: Option<String>,
    pub name: String,
    pub adapter_id: String,
    pub directory: String,
}

impl BackendDraft {
    pub fn new(registry: &AdapterRegistry) -> Self {
        Self {
            original_id: None,
            name: String::new(),
            adapter_id: registry.adapters().next().map(|a| a.id().to_string()).unwrap_or_default(),
            directory: String::new(),
        }
    }

    pub fn from_backend(backend: &LocalBackend) -> Self {
        Self {
            original_id: Some(backend.id.clone()),
            name: backend.name.clone(),
            adapter_id: backend.adapter.clone(),
            directory: backend.directory.to_string_lossy().into_owned(),
        }
    }

    /// Id the backend will be saved under.
    pub fn resolved_id(&self, workspace: &LoadedWorkspace) -> String {
        if let Some(id) = &self.original_id {
            return id.clone();
        }
        let taken = |candidate: &str| workspace.backends.iter().any(|b| b.id == candidate);
        unique_id(&slugify(&self.name), taken)
    }

    pub fn to_backend(&self, id: String) -> LocalBackend {
        LocalBackend::new(
            id,
            self.name.trim().to_string(),
            self.adapter_id.clone(),
            self.directory.trim().to_string(),
        )
    }

    /// Validates name, adapter and directory/executable.
    pub fn validate(&self, workspace: &LoadedWorkspace, registry: &AdapterRegistry) -> Vec<ValidationIssue> {
        let id = self.resolved_id(workspace);
        let backend = self.to_backend(id);
        validate_backend(&backend, registry, &workspace.root)
    }
}

/// Resolves the executable for the backend draft (directory when provided, otherwise PATH).
/// Returns the resolved executable path, or an executable-resolution error message.
pub fn check_executable(
    draft: &BackendDraft,
    workspace: &LoadedWorkspace,
    registry: &AdapterRegistry,
) -> Result<Option<String>, String> {
    let directory = draft.directory.trim();
    let Some(adapter) = registry.get(&draft.adapter_id) else {
        return Err("Select an adapter.".to_string());
    };
    let dir = if directory.is_empty() {
        None
    } else {
        Some(resolve_path(&workspace.root, directory))
    };
    match adapter.resolve_executable(dir.as_deref()) {
        Ok(exe) => Ok(Some(exe.to_string_lossy().into_owned())),
        Err(e) => Err(e.to_string()),
    }
}

/// Runtime kind label for the profile editor model field.
pub fn model_source_kind_for_schema(
    backend_id: Option<&str>,
    workspace: &LoadedWorkspace,
    registry: &AdapterRegistry,
) -> ModelSourceKind {
    backend_id
        .and_then(|id| workspace.backend(id))
        .and_then(|b| registry.get(&b.adapter))
        .map(|a| a.model_source_kind())
        .unwrap_or(ModelSourceKind::GgufFile)
}

/// Draft of a System Prompt being created or edited in the settings dialog (D4).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PromptDraft {
    /// Id of the prompt being edited (`None` for new prompts).
    pub original_id: Option<String>,
    pub name: String,
    /// Comma-separated tags as typed in the dialog.
    pub tags_text: String,
    pub text: String,
}

impl PromptDraft {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_prompt(prompt: &SystemPrompt) -> Self {
        Self {
            original_id: Some(prompt.id.clone()),
            name: prompt.name.clone(),
            tags_text: prompt.tags.join(", "),
            text: prompt.text.clone(),
        }
    }

    /// Parses the comma-separated tags: trimmed, empty entries dropped (duplicates are
    /// normalized by the store on save).
    pub fn tags(&self) -> Vec<String> {
        self.tags_text
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// Id the prompt will be saved under: stable for edits, slug of the name + suffix for new
    /// prompts so an existing file is never overwritten.
    pub fn resolved_id(&self, workspace: &LoadedWorkspace) -> String {
        if let Some(id) = &self.original_id {
            return id.clone();
        }
        let taken = |candidate: &str| workspace.system_prompts.iter().any(|p| p.id == candidate);
        unique_id(&slugify(&self.name), taken)
    }

    pub fn id_hint(&self, workspace: &LoadedWorkspace) -> String {
        if let Some(id) = &self.original_id {
            format!("ID: {id} (stable, matches the file name system-prompts/{id}.json)")
        } else if self.name.trim().is_empty() {
            "ID will be generated from the name on save.".to_string()
        } else {
            format!("ID will be generated from the name on save: {}", self.resolved_id(workspace))
        }
    }

    pub fn to_prompt(&self, id: String) -> SystemPrompt {
        SystemPrompt::new(id, self.name.trim().to_string(), self.tags(), self.text.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llamanager_core::adapter::llama_cpp::ADAPTER_ID;
    use llamanager_core::adapter::Adapter;
    use llamanager_core::validation::has_errors;
    use llamanager_core::adapter::LlamaCppAdapter;
    use llamanager_core::store::{open_workspace, save_profile};
    use std::path::PathBuf;

    fn setup() -> (tempfile::TempDir, LoadedWorkspace, AdapterRegistry) {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().to_path_buf();
        let bin = ws.join("llama.cpp/bin");
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join(LlamaCppAdapter::executable_file_name());
        fs::write(&exe, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::create_dir_all(ws.join("models")).unwrap();
        fs::write(ws.join("models/m.gguf"), b"gguf").unwrap();
        let backend = LocalBackend::new(
            "llama-cpp-1-1-1-dev",
            "llama.cpp (v1.1.1-dev)",
            ADAPTER_ID,
            "llama.cpp/bin",
        );
        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();
        llamanager_core::store::save_backend(&loaded, &registry, &backend).unwrap();
        let loaded = open_workspace(&ws, &registry).unwrap();
        (dir, loaded, registry)
    }

    #[test]
    fn option_draft_text_editing_and_errors() {
        let schema = LlamaCppAdapter.option_schema();
        let find = |key: &str| schema.iter().find(|s| s.key == key).unwrap();
        let mut d = OptionDraft::default_for(find("ctx_size"));
        assert!(!d.set && d.value(find("ctx_size")).is_none());

        d.set_raw(find("ctx_size"), "131072");
        assert!(d.set && d.parse_error.is_none());
        assert_eq!(d.value(find("ctx_size")), Some(serde_json::json!(131072)));

        // Typing an invalid intermediate value keeps the field "set" but without a value.
        d.set_raw(find("ctx_size"), "13107x");
        assert!(d.set && d.parsed.is_none());
        assert_eq!(d.parse_error.as_deref(), Some("Must be an integer."));
        assert_eq!(d.value(find("ctx_size")), None);

        // Range error.
        d.set_raw(find("ctx_size"), "-4");
        assert!(d.parse_error.as_deref().unwrap().contains("between 0 and 100000000"));

        // Clearing the field returns to "unset".
        d.set_raw(find("ctx_size"), "");
        assert!(!d.set && d.parse_error.is_none() && d.raw.is_empty());

        // Floats keep raw text and format canonically in JSON.
        let mut t = OptionDraft::default_for(find("temperature"));
        t.set_raw(find("temperature"), "1");
        assert_eq!(t.value(find("temperature")), Some(serde_json::json!(1.0)));
        assert_eq!(t.raw, "1");
        t.set_raw(find("temperature"), "0.6");
        assert_eq!(t.value(find("temperature")), Some(serde_json::json!(0.6)));
        t.set_raw(find("temperature"), "9");
        assert!(t.parse_error.is_some());
    }

    #[test]
    fn option_draft_bool_and_enum() {
        let schema = LlamaCppAdapter.option_schema();
        let find = |key: &str| schema.iter().find(|s| s.key == key).unwrap();

        // metrics: default false -> toggling on sets the key, toggling off drops it.
        let mut m = OptionDraft::default_for(find("metrics"));
        assert!(!m.set && !m.bool_value);
        m.toggle_bool(find("metrics"), true);
        assert!(m.set && m.bool_value);
        m.toggle_bool(find("metrics"), false);
        assert!(!m.set && !m.bool_value);

        // jinja: default true -> toggling off sets the key, back on drops it.
        let mut j = OptionDraft::default_for(find("jinja"));
        assert!(!j.set && j.bool_value);
        j.toggle_bool(find("jinja"), false);
        assert!(j.set && !j.bool_value);
        j.toggle_bool(find("jinja"), true);
        assert!(!j.set && j.bool_value);

        // enum: selecting the default value drops the key; another value sets it.
        let mut fa = OptionDraft::default_for(find("flash_attn"));
        assert_eq!(fa.enum_value, "auto");
        fa.select_enum(find("flash_attn"), 1); // "on"
        assert!(fa.set && fa.enum_value == "on");
        assert_eq!(fa.value(find("flash_attn")), Some(serde_json::json!("on")));
        fa.select_enum(find("flash_attn"), 0); // "auto"
        assert!(!fa.set && fa.enum_value == "auto");

        // reset clears set state and errors.
        let mut c = OptionDraft::default_for(find("ctx_size"));
        c.set_raw(find("ctx_size"), "abc");
        c.reset(find("ctx_size"));
        assert_eq!(c, OptionDraft::default_for(find("ctx_size")));
    }

    #[test]
    fn draft_roundtrip_from_and_to_profile() {
        let (_dir, ws, registry) = setup();
        let mut profile = Profile::new("p1", "P1", "llama-cpp-1-1-1-dev", "models/m.gguf", "127.0.0.1", 8082);
        profile.options.insert("alias".into(), serde_json::json!("p1"));
        profile.options.insert("ctx_size".into(), serde_json::json!(65536));
        profile.options.insert("flash_attn".into(), serde_json::json!(true));
        profile.options.insert("temperature".into(), serde_json::json!(1));
        profile.options.insert("top_p".into(), serde_json::json!(0.95));
        profile.extra_args = vec!["--verbose".into(), "x".into()];
        save_profile(&ws, &registry, &profile).unwrap();
        let ws = open_workspace(&ws.root, &registry).unwrap();

        let draft = ProfileDraft::from_profile(&profile, &ws, &registry);
        assert!(!draft.dirty);
        assert_eq!(draft.mode, DraftMode::Existing);
        assert_eq!(draft.id.as_deref(), Some("p1"));
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &registry).unwrap();
        let rebuilt = draft.to_profile("p1".into(), schema).unwrap();
        // Values are normalized to the schema types (flash_attn bool -> "on", 1 -> 1.0);
        // everything else is identical.
        let mut expected = profile.clone();
        expected.options.insert("flash_attn".into(), serde_json::json!("on"));
        expected.options.insert("temperature".into(), serde_json::json!(1.0));
        assert_eq!(rebuilt, expected);
        assert!(validate_draft(&draft, &ws, &registry).is_empty());

        // flash_attn boolean in JSON maps to the "on" enum chip.
        let fa = schema.iter().position(|s| s.key == "flash_attn").unwrap();
        assert_eq!(draft.options[fa].enum_value, "on");
        assert!(draft.options[fa].set);
        // temperature 1 -> raw "1.0" in the UI, stored back as 1.0.
        let temp = schema.iter().position(|s| s.key == "temperature").unwrap();
        assert_eq!(draft.options[temp].raw, "1.0");
    }

    #[test]
    fn new_draft_defaults_and_id_generation() {
        let (_dir, ws, registry) = setup();
        let mut draft = ProfileDraft::new(&ws, &registry);
        assert_eq!(draft.mode, DraftMode::New);
        assert_eq!(draft.backend_id.as_deref(), Some("llama-cpp-1-1-1-dev"));
        assert_eq!(draft.host, "127.0.0.1");
        assert_eq!(draft.port_text, "8080");
        assert!(!draft.dirty);
        assert_eq!(draft.resolved_id(&ws), "item"); // empty name falls back to a valid slug

        draft.name = "Qwen3.5 4B — Coder".into();
        draft.model = "models/m.gguf".into();
        assert_eq!(draft.resolved_id(&ws), "qwen3-5-4b-coder");

        // Existing id is preserved even when the name changes.
        let mut existing = ProfileDraft::from_profile(
            &Profile::new("my-id", "My Name", "llama-cpp-1-1-1-dev", "models/m.gguf", "127.0.0.1", 8080),
            &ws,
            &registry,
        );
        existing.name = "Renamed".into();
        assert_eq!(existing.resolved_id(&ws), "my-id");

        // Port selection skips used ports.
        let profiles = vec![
            Profile::new("a", "A", "b", "m", "127.0.0.1", 8080),
            Profile::new("b", "B", "b", "m", "127.0.0.1", 8081),
        ];
        assert_eq!(next_free_port(&profiles), 8082);
        assert_eq!(next_free_port(&[]), 8080);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn mlx_draft_schema_validation_and_model_notes() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().to_path_buf();
        let bin = ws.join("mlx-vlm/.venv/bin");
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join("python");
        fs::write(
            &exe,
            "#!/bin/sh\nif [ \"$1\" = \"-c\" ]; then echo 0.8.6; exit 0; fi\nexit 0\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let snap = ws.join("models/minicpm5-15b-mlx");
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("config.json"), r#"{"model_type":"minicpm5_moe"}"#).unwrap();
        fs::write(snap.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap.join("model.safetensors"), b"weights").unwrap();

        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();
        let backend = LocalBackend::new("mlx-1", "MLX-VLM (v0.8.6)", "mlx-vlm", "mlx-vlm/.venv/bin");
        llamanager_core::store::save_backend(&loaded, &registry, &backend).unwrap();
        let ws_loaded = open_workspace(&ws, &registry).unwrap();
        let health = ws_loaded.health("mlx-1").unwrap();
        assert!(health.is_ok(), "{:?}", health.error);
        assert!(health.version_warning.is_none(), "fake version matches VCG");
        assert_eq!(health.version.as_deref(), Some("v0.8.6"));

        let profile = Profile::new(
            "mlx-minicpm5",
            "MiniCPM5 MLX",
            "mlx-1",
            "models/minicpm5-15b-mlx",
            "127.0.0.1",
            8084,
        );
        let draft = ProfileDraft::from_profile(&profile, &ws_loaded, &registry);
        let schema = schema_for_backend(Some("mlx-1"), &ws_loaded, &registry).unwrap();
        assert_eq!(
            schema.iter().map(|s| s.key).collect::<Vec<_>>(),
            vec![
                "enable_thinking",
                "thinking_budget",
                "max_tokens",
                "prefill_step_size",
                "max_kv_size",
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repetition_penalty"
            ]
        );
        assert_eq!(model_note(&draft, &ws_loaded, &registry).1, "none");
        assert!(!has_errors(&validate_draft(&draft, &ws_loaded, &registry)));

        let mut missing = draft.clone();
        missing.model = "models/missing-mlx".into();
        assert_eq!(model_note(&missing, &ws_loaded, &registry).1, "warning");
        assert!(validate_draft(&missing, &ws_loaded, &registry)
            .iter()
            .any(|i| i.field == "model" && i.is_error()));

        let mut wrong = draft.clone();
        wrong.model = "models/not-gguf.txt".into();
        fs::write(ws.join("models/not-gguf.txt"), "x").unwrap();
        assert_eq!(model_note(&wrong, &ws_loaded, &registry).1, "error");
    }

    #[test]
    fn validate_draft_reports_field_errors() {
        let (_dir, ws, registry) = setup();
        let schema = schema_for_backend(Some("llama-cpp-1-1-1-dev"), &ws, &registry).unwrap();
        let mut draft = ProfileDraft::new(&ws, &registry);
        draft.name = "  ".into();
        draft.host = "bad host".into();
        draft.port_text = "70000".into();
        draft.model = "".into();
        let ctx = schema.iter().position(|s| s.key == "ctx_size").unwrap();
        draft.options[ctx].set_raw(&schema[ctx], "abc");
        draft.extra_args = vec!["".into(), "--ok".into()];

        let issues = validate_draft(&draft, &ws, &registry);
        let fields: Vec<&str> = issues.iter().map(|i| i.field.as_str()).collect();
        for expected in ["name", "host", "port", "model", "extra_args[0]", "options.ctx_size"] {
            assert!(fields.contains(&expected), "missing {expected} in {fields:?}");
        }
        assert!(has_errors(&issues));

        // Fix everything -> only optional warnings remain.
        draft.name = "Good".into();
        draft.host = "127.0.0.1".into();
        draft.port_text = "8080".into();
        draft.model = "models/m.gguf".into();
        draft.options[ctx].set_raw(&schema[ctx], "4096");
        draft.extra_args = vec!["--ok".into()];
        let issues = validate_draft(&draft, &ws, &registry);
        assert!(!has_errors(&issues), "{issues:?}");

        // Missing model file -> warning, not a blocking error.
        draft.model = "models/missing.gguf".into();
        let issues = validate_draft(&draft, &ws, &registry);
        assert!(!has_errors(&issues));
        assert!(issues.iter().any(|i| !i.is_error() && i.field == "model"));

        // No backend selected -> blocking backend error.
        draft.model = "models/m.gguf".into();
        draft.backend_id = None;
        draft.set_schema(schema, &[]);
        let issues = validate_draft(&draft, &ws, &registry);
        assert!(issues.iter().any(|i| i.field == "backend" && i.is_error()));

        let (note, level) = model_note(&draft, &ws, &registry);
        assert_eq!(level, "none");
        assert!(note.is_empty());
    }

    #[test]
    fn model_note_levels() {
        let (_dir, ws, registry) = setup();
        let mut draft = ProfileDraft::new(&ws, &registry);
        draft.model = "models/missing.gguf".into();
        assert_eq!(model_note(&draft, &ws, &registry).1, "warning");
        draft.model = "models/m.gguf".into();
        assert_eq!(model_note(&draft, &ws, &registry).1, "none");
        fs::write(ws.root.join("models/not-gguf.txt"), "x").unwrap();
        draft.model = "models/not-gguf.txt".into();
        assert_eq!(model_note(&draft, &ws, &registry).1, "error");
        draft.model = "models".into();
        assert_eq!(model_note(&draft, &ws, &registry).1, "error");
    }

    #[test]
    fn fermion_draft_schema_validation_and_model_notes() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().to_path_buf();
        let bin = ws.join("fermion/bin");
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join("fermion");
        fs::write(&exe, "#!/bin/sh\necho 'fermion 0.3.45'\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::create_dir_all(ws.join("models")).unwrap();
        fs::write(ws.join("models/n2.weights"), b"weights").unwrap();
        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();
        let backend = LocalBackend::new("fermion-1", "Fermion (v0.3.45)", "fermion", "fermion/bin");
        llamanager_core::store::save_backend(&loaded, &registry, &backend).unwrap();
        let ws_loaded = open_workspace(&ws, &registry).unwrap();
        let health = ws_loaded.health("fermion-1").unwrap();
        assert!(health.is_ok(), "{:?}", health.error);
        assert!(health.version_warning.is_none(), "fake version matches VCG");

        let mut profile = Profile::new(
            "n2",
            "Neutrino-2",
            "fermion-1",
            "models/n2.weights",
            "127.0.0.1",
            8080,
        );
        profile.options.insert("ctx".into(), serde_json::json!(131072));
        let draft = ProfileDraft::from_profile(&profile, &ws_loaded, &registry);
        let schema = schema_for_backend(Some("fermion-1"), &ws_loaded, &registry).unwrap();
        assert_eq!(schema.iter().map(|s| s.key).collect::<Vec<_>>(), vec![
            "ctx", "kv", "effort", "served_model_name", "temperature", "top_p", "max_new", "no_spec"
        ]);
        assert!(!has_errors(&validate_draft(&draft, &ws_loaded, &registry)));
        assert_eq!(model_note(&draft, &ws_loaded, &registry).1, "none");

        // Missing local path is a blocking error and the live note is an error.
        let mut missing = draft.clone();
        missing.model = "models/missing.weights".into();
        assert_eq!(model_note(&missing, &ws_loaded, &registry).1, "error");
        assert!(validate_draft(&missing, &ws_loaded, &registry)
            .iter()
            .any(|i| i.field == "model" && i.is_error()));

        // Legacy .gguf requires explicit opt-in via extra_args.
        fs::write(ws.join("models/legacy.gguf"), b"gguf").unwrap();
        let mut gguf = draft.clone();
        gguf.model = "models/legacy.gguf".into();
        assert_eq!(model_note(&gguf, &ws_loaded, &registry).1, "error");
        gguf.extra_args = vec!["--allow-legacy-gguf".into()];
        assert_eq!(model_note(&gguf, &ws_loaded, &registry).1, "none");
        assert!(!has_errors(&validate_draft(&gguf, &ws_loaded, &registry)));

        // Unknown option key for the Fermion schema is rejected by adapter validation.
        let mut options = draft.options_map(schema);
        options.insert("alias".into(), serde_json::json!("x"));
        let profile = Profile {
            schema_version: SCHEMA_VERSION,
            id: "n2".into(),
            name: "N2".into(),
            backend: "fermion-1".into(),
            model: "models/n2.weights".into(),
            host: "127.0.0.1".into(),
            port: 8080,
            options,
            extra_args: Vec::new(),
        };
        let backend = ws_loaded.backend("fermion-1").unwrap();
        let issues = llamanager_core::adapter::FermionAdapter.validate_profile(
            &profile,
            backend,
            &ws_loaded.root,
        );
        assert!(issues.iter().any(|i| i.field == "options.alias" && i.is_error()), "{issues:?}");
    }

    #[test]
    fn set_schema_preserves_matching_keys() {
        let (_dir, ws, registry) = setup();
        let schema = schema_for_backend(Some("llama-cpp-1-1-1-dev"), &ws, &registry).unwrap();
        let mut draft = ProfileDraft::new(&ws, &registry);
        let ctx = schema.iter().position(|s| s.key == "ctx_size").unwrap();
        draft.options[ctx].set_raw(&schema[ctx], "8192");
        let mut new_schema = schema.to_vec();
        new_schema.retain(|s| s.key != "metrics");
        new_schema.push(LlamaCppAdapter.option_schema()[0]);
        let old = draft.options.clone();
        draft.set_schema(schema, &new_schema);
        assert_eq!(draft.options.len(), new_schema.len());
        let new_ctx = new_schema.iter().position(|s| s.key == "ctx_size").unwrap();
        assert_eq!(draft.options[new_ctx], old[ctx]);
    }

    #[test]
    fn backend_draft_validation_and_ids() {
        let (_dir, ws, registry) = setup();
        // New backend: id derives from the name, directory must contain the executable.
        let mut draft = BackendDraft::new(&registry);
        assert_eq!(draft.adapter_id, ADAPTER_ID);
        draft.name = "Lab llama.cpp".into();
        draft.directory = ws.root.join("models").to_string_lossy().into_owned();
        let id = draft.resolved_id(&ws);
        assert_eq!(id, "lab-llama-cpp");
        let issues = draft.validate(&ws, &registry);
        assert!(issues.iter().any(|i| i.field == "directory" && i.message.contains("not found")));

        draft.directory = ws.root.join("llama.cpp/bin").to_string_lossy().into_owned();
        assert!(draft.validate(&ws, &registry).is_empty());
        assert_eq!(check_executable(&draft, &ws, &registry).unwrap().unwrap(), ws.root.join("llama.cpp/bin/llama-server").to_string_lossy());

        draft.name = "  ".into();
        draft.directory = "".into();
        let issues = draft.validate(&ws, &registry);
        let fields: Vec<&str> = issues.iter().map(|i| i.field.as_str()).collect();
        assert!(fields.contains(&"name") && fields.contains(&"directory"), "{fields:?}");
        assert!(check_executable(&draft, &ws, &registry).is_err());

        // Unknown adapter is reported.
        draft.name = "X".into();
        draft.adapter_id = "nope@1".into();
        draft.directory = "/tmp".into();
        let issues = draft.validate(&ws, &registry);
        assert!(issues.iter().any(|i| i.field == "adapter"));

        // Editing keeps the original id and unique ids avoid collisions.
        let existing = ws.backends[0].clone();
        let edit = BackendDraft::from_backend(&existing);
        assert_eq!(edit.resolved_id(&ws), existing.id);
        assert_eq!(edit.to_backend(existing.id.clone()), existing);
        let mut fresh = BackendDraft::new(&registry);
        fresh.name = "llama-cpp-1-1-1-dev".into();
        assert_eq!(fresh.resolved_id(&ws), "llama-cpp-1-1-1-dev-2");
        let _ = PathBuf::new();
    }

    #[test]
    fn register_draft_from_temporary_profile_is_prefilled_and_roundtrips() {
        let (dir, ws, registry) = setup();
        let model = dir.path().join("models/m.gguf");
        let model_c = fs::canonicalize(&model).unwrap().to_string_lossy().into_owned();
        let exe = dir.path().join("llama.cpp/bin").join(LlamaCppAdapter::executable_file_name());
        let argv: Vec<String> = vec![
            exe.to_string_lossy().into_owned(),
            "-m".into(), model.to_string_lossy().into_owned(),
            "--host".into(), "localhost".into(),
            "--port".into(), "8123".into(),
            "--alias".into(), "external-one".into(),
            "-c".into(), "4096".into(),
            "-ngl".into(), "all".into(),
            "--no-jinja".into(),
            "--verbose".into(),
            "-o".into(), "x".into(),
        ];
        let spec = LlamaCppAdapter.parse_launch_spec(&argv, None).unwrap();
        let temp = TemporaryProfile {
            id: llamanager_core::discovery::temp_id(4242),
            pid: 4242,
            backend_id: "llama-cpp-1-1-1-dev".into(),
            adapter_id: ADAPTER_ID.into(),
            raw_command: "llama-server …".into(),
            parsed: Some(spec),
            parse_error: None,
            name: "external-one".into(),
            model: model_c.clone(),
            alias: Some("external-one".into()),
            host: Some("127.0.0.1".into()),
            port: Some(8123),
            started_at_unix: None,
        };

        let draft = ProfileDraft::from_temporary_profile(&temp, &ws, &registry).expect("registerable");
        assert_eq!(draft.mode, DraftMode::New);
        assert!(draft.id.is_none() && draft.dirty, "new dirty draft: nothing is saved until the user saves");
        assert_eq!(draft.name, "external-one");
        assert_eq!(draft.backend_id.as_deref(), Some("llama-cpp-1-1-1-dev"));
        assert_eq!(draft.model, model_c);
        assert_eq!(draft.host, "127.0.0.1", "host is stored normalized");
        assert_eq!(draft.port_text, "8123");
        let schema = LlamaCppAdapter.option_schema();
        let opt = |key: &str| -> Option<Value> {
            let index = schema.iter().position(|s| s.key == key).unwrap();
            draft.options[index].value(&schema[index])
        };
        assert_eq!(opt("alias"), Some(serde_json::json!("external-one")));
        assert_eq!(opt("ctx_size"), Some(serde_json::json!(4096)));
        assert_eq!(opt("jinja"), Some(serde_json::json!(false)));
        assert_eq!(opt("n_gpu_layers"), None, "`-ngl all` is not representable in the schema and stays unset");
        assert_eq!(draft.extra_args, vec!["--verbose", "-o", "x"]);

        // The saved profile built from the draft (minus the unrepresentable option) parses
        // back to the same canonical spec as the running process.
        let profile = draft.to_profile(draft.resolved_id(&ws), schema).unwrap();
        assert_eq!(profile.id, "external-one");
        assert_eq!(profile.port, 8123);
        let backend = ws.backend("llama-cpp-1-1-1-dev").unwrap();
        let saved_spec = LlamaCppAdapter.launch_spec(&profile, backend, &ws.root).unwrap();
        let mut expected = temp.parsed.clone().unwrap();
        expected.options.remove("n_gpu_layers");
        assert_eq!(saved_spec, expected);

        // Unparseable temporary profiles cannot be registered.
        let mut raw = temp.clone();
        raw.parsed = None;
        raw.parse_error = Some("no model specified (-m / --model)".into());
        assert!(ProfileDraft::from_temporary_profile(&raw, &ws, &registry).is_none());
    }

    #[test]
    fn sentence_formatting() {
        assert_eq!(sentence("must be an integer"), "Must be an integer.");
        assert_eq!(sentence("must be one of: a, b"), "Must be one of: a, b.");
        assert_eq!(sentence(""), "");
    }

    #[test]
    fn prompt_draft_ids_tags_and_roundtrip() {
        let (_dir, mut ws, _registry) = setup();
        let draft = PromptDraft::new();
        assert_eq!(draft.resolved_id(&ws), "item", "empty name falls back to a valid slug");
        assert!(draft.id_hint(&ws).contains("will be generated"));

        let draft = PromptDraft {
            original_id: None,
            name: "Strict Code Reviewer".into(),
            tags_text: " coding , review,  , english, ".into(),
            text: "You are a strict senior code reviewer.".into(),
        };
        assert_eq!(draft.tags(), vec!["coding", "review", "english"]);
        assert_eq!(draft.resolved_id(&ws), "strict-code-reviewer");
        assert!(draft.id_hint(&ws).contains("strict-code-reviewer"));

        let prompt = draft.to_prompt(draft.resolved_id(&ws));
        assert_eq!(prompt.id, "strict-code-reviewer");
        assert_eq!(prompt.name, "Strict Code Reviewer");
        assert_eq!(prompt.text, "You are a strict senior code reviewer.");
        assert_eq!(prompt.schema_version, 1);
        assert_eq!(prompt.tags, vec!["coding", "review", "english"]);

        // A second prompt with the same name gets a unique id and never overwrites the first.
        ws.system_prompts.push(prompt.clone());
        assert_eq!(draft.resolved_id(&ws), "strict-code-reviewer-2");

        // Editing keeps the original id stable even after renaming.
        let mut edit = PromptDraft::from_prompt(&prompt);
        assert_eq!(edit.tags_text, "coding, review, english");
        edit.name = "Renamed".into();
        assert_eq!(edit.resolved_id(&ws), "strict-code-reviewer");
        assert!(edit.id_hint(&ws).contains("stable"));
        assert_eq!(edit.to_prompt(edit.resolved_id(&ws)).name, "Renamed");

        // Blank tags parse to an empty list.
        let untagged = PromptDraft { tags_text: " , ".into(), ..PromptDraft::new() };
        assert!(untagged.tags().is_empty());
    }
}
